"""EPIC-A revision: experiments asked for by the reviewer, on the 3GPP TDL sources.

run() is the simulator of epic_a3c.run (same traffic, same random stream, same
EPIC-A, OLLA, SALAD and Thompson sampling), with these additions. With all of
them at their defaults it gives exactly the numbers of epic_a3c.run.
  report_bias, bias_spread  SNR report error with a mean: every session draws a
                            bias N(report_bias, bias_spread^2) dB; positive means
                            the report is optimistic (point 6)
  report_delay              the report describes the SNR of report_delay slots ago (point 6)
  "... + Doppler DM-RS"     OLLA or SALAD with the DM-RS chosen from a Doppler speed
                            estimate (smoothed, available every slot) (point 7)
  dmrs_mode                 "slot": any DM-RS in any slot (the paper's model)
                            "dci":  only the patterns in dmrs_set, switched per slot by
                                    DCI (several preconfigured PUSCH configurations)
                            "rrc":  one pattern at a time; a change is requested every
                                    dmrs_period slots and takes effect dmrs_delay slots
                                    later (RRC reconfiguration); a new session may start
                                    with any pattern (point 8)
  widen                     with "rrc": EPIC-A picks the pattern it requests with the
                            plausible set widened by one speed class, since the speed
                            may change before the next chance to switch
  session_log               certification data (point 4): (user, start, group, errors,
                            slots) of every session that starts by slot
                            n_slots - max_session, so it always ends within the run
  diag                      diagnostics for Assumptions 1 and 2 (point 5)
"""
import itertools, os
import numpy as np
import pandas as pd
import ckpt
import epic_a3c as E
from epic_a2 import Tables, guess_confusion, _select

EPIC = "EPIC-A3 + Doppler"
SPECS = dict(E.SPECS)
SPECS.update({
    "OLLA + Doppler DM-RS":  dict(kind="olla", dmrs="doppler"),
    "SALAD + Doppler DM-RS": dict(kind="salad", dmrs="doppler"),
})
BASE = [EPIC, "OLLA-speed-rule", "OLLA + Doppler DM-RS", "SALAD + speed-rule DM-RS",
        "SALAD + Doppler DM-RS", "Joint Thompson sampling"]
BASELINES = BASE[1:]
MS = 300             # session cap in slots, as in Part 3 and stage 5a


def run(T, alpha=0.10, n_users=1000, n_slots=2000, p_wrong=0.2, mean_session=100,
        p_speed_change=1 / 200, forget=0.98, snr_report_std=1.0, eta=0.02,
        snr_mean_range=(3, 25), shadow_std=2.0, shadow_corr=0.98,
        det_window=10, det_k=3, doppler_std=0.4, seed=0, policies=(EPIC,),
        delta=0.05, reset_factor=0.5, robust_lam0=None, max_session=MS, salad=None,
        report_bias=0.0, bias_spread=0.0, report_delay=0,
        dmrs_mode="slot", dmrs_set=None, dmrs_period=1, dmrs_delay=0, widen=False,
        session_log=False, diag=False, start_offset=0.0, bl_det=0.0, trace_user=None, force=(), harq_delay=0, int_p=0.0, int_len=20, int_inr=(0.0, 6.0),
        track_step=1.0, track_step_cell=2.0, widen_up=False):
    SAL = dict(E.SALAD, **(salad or {}))
    rng = np.random.default_rng(seed)
    rng_x = np.random.default_rng(seed + 4242)          # extra randomness of this module: never shifts the main stream
    rng_bl = np.random.default_rng(seed + 555)          # baselines' own randomness, as in epic_a3c
    S, A, M = T.S, T.A, T.M
    speeds = np.array(T.cfg["speeds_kmh"], float)
    logv = np.log(speeds)
    C = guess_confusion(S, p_wrong)
    priors = {"map": C.T / C.T.sum(1, keepdims=True), "flat": np.full((S, S), 1.0 / S)}
    priors["tempered"] = 0.5 * priors["map"] + 0.5 * priors["flat"]
    for p in policies:
        if SPECS[p]["kind"] == "epic" and not SPECS[p]["robust"]:
            pass
    lam_start = alpha if robust_lam0 is None else robust_lam0
    thr = np.full((A, M), np.inf)
    for a in range(A):
        for m in range(M):
            okq = np.where(T.true[0, :, a, m] <= alpha)[0]
            if len(okq):
                thr[a, m] = T.snr[okq[0]]
    rule = np.minimum(np.arange(S), A - 1)
    step_down = 0.5
    step_up = step_down * alpha / (1 - alpha)
    rows = np.arange(n_users)

    # DM-RS switching model
    allowed = np.ones(A, bool)
    if dmrs_mode == "dci":
        allowed[:] = False; allowed[list(dmrs_set)] = True
    elif dmrs_mode not in ("slot", "rrc"):
        raise ValueError(dmrs_mode)
    aset = np.where(allowed)[0]
    to_allowed = np.array([aset[aset >= a][0] if (aset >= a).any() else aset[-1] for a in range(A)])
    phase = rng_x.integers(0, max(dmrs_period, 1), n_users)
    nb = np.zeros((S, S), bool)                          # speed classes next to each other
    for g in range(S):
        nb[g, max(g - 1, 0):g + 2] = True

    true_g = rng.integers(0, S, n_users)
    guess = np.array([rng.choice(S, p=C[g]) for g in true_g])
    snr_mean = rng.uniform(*snr_mean_range, n_users)
    shadow = rng.normal(0, shadow_std, n_users)
    bias = report_bias + bias_spread * rng_x.standard_normal(n_users)
    buf = None                                           # past SNRs, for the report delay
    rng_i = np.random.default_rng(seed + 9191)          # interference randomness: never shifts the main stream
    i_on = np.zeros(n_users, bool); i_pen = np.zeros(n_users)

    def new_state():
        return dict(off=np.zeros(n_users), lam=np.zeros(n_users),
                    logprior=np.zeros((n_users, S)), logpost=np.zeros((n_users, S)),
                    nack=np.zeros((n_users, det_window)), vh=np.zeros(n_users),
                    acur=np.zeros(n_users, int), apend=np.zeros(n_users, int),
                    tapp=np.full(n_users, np.inf), init=np.ones(n_users, bool),
                    g_err=np.zeros(S), g_n=np.zeros(S), g_bits=np.zeros(S), g_dmrs=np.zeros(S),
                    su_err=np.zeros((n_users, S)), su_n=np.zeros((n_users, S)),
                    log=[],
                    d_lam0=np.zeros(S), d_lam0_miss=np.zeros(S), d_miss=np.zeros(S), d_fb=np.zeros(S),
                    d_fb_miss=np.zeros(S), d_pt=0.0, d_r=0.0, d_n=0.0,
                    sd=np.zeros(n_users), sE=np.zeros(n_users), hb=np.zeros((n_users, SAL["T"])),
                    hn=np.zeros((n_users, SAL["T"])), hc=np.zeros(n_users), bh=np.zeros(n_users))
    pol = {p: new_state() for p in policies}
    if any(SPECS[p]["kind"] == "salad" for p in policies):
        sal_c, sal_s = E.logistic_fit(T)

    if session_log and not max_session:
        raise ValueError("session_log needs a max_session")
    start = np.zeros(n_users)

    def close_sessions(p, idx):
        st = pol[p]
        if session_log:
            keep = idx[start[idx] <= n_slots - max_session]       # these sessions always end by the horizon
            r, g = np.nonzero(st["su_n"][keep] > 0)
            st["log"].append(np.stack([keep[r], start[keep[r]], g, st["su_err"][keep[r], g],
                                       st["su_n"][keep[r], g]], 1).astype(np.int32))
        st["su_err"][idx] = 0.0; st["su_n"][idx] = 0.0

    def fresh(p, idx):
        st, sp = pol[p], SPECS[p]
        st["off"][idx] = start_offset if sp["kind"] == "olla" else 0.0
        st["nack"][idx] = 0.0
        st["init"][idx] = True; st["tapp"][idx] = np.inf
        st["vh"][idx] = logv[guess[idx]]
        if sp["kind"] == "salad":
            st["sd"][idx] = start_offset; st["sE"][idx] = 0.0; st["hb"][idx] = 0.0; st["hn"][idx] = 0.0; st["hc"][idx] = 0
        if sp["kind"] == "ts":
            st["logprior"][idx] = np.log(1.0 / S); st["logpost"][idx] = np.log(1.0 / S)
            if sp.get("lam"):
                st["lam"][idx] = lam_start
        if sp.get("track") == "user":
            st["bh"][idx] = 0.0
        if sp["kind"] == "epic":
            st["lam"][idx] = lam_start
            st["logprior"][idx] = np.log(priors[sp["prior"]][guess[idx]] + 1e-12)
            st["logpost"][idx] = st["logprior"][idx]

    for p in policies:
        fresh(p, rows)

    age = np.zeros(n_users)
    for t in range(n_slots):
        new = rng.random(n_users) < 1.0 / mean_session
        if max_session:
            new |= age >= max_session
        age = np.where(new, 0, age) + 1
        if new.any():
            idx = np.where(new)[0]
            for p in policies:
                close_sessions(p, idx)
            k = int(new.sum())
            true_g[new] = rng.integers(0, S, k)
            guess[new] = np.array([rng.choice(S, p=C[g]) for g in true_g[new]])
            snr_mean[new] = rng.uniform(*snr_mean_range, k)
            shadow[new] = rng.normal(0, shadow_std, k)
            if bias_spread > 0:
                bias[new] = report_bias + bias_spread * rng_x.standard_normal(k)
            start[new] = t
            for p in policies:
                fresh(p, idx)
        ch = rng.random(n_users) < p_speed_change
        if ch.any():
            true_g[ch] = np.clip(true_g[ch] + rng.choice([-1, 1], ch.sum()), 0, S - 1)
        for (fu, ft, fg) in force:
            if t >= ft:
                true_g[fu] = fg

        shadow = shadow_corr * shadow + np.sqrt(1 - shadow_corr ** 2) * rng.normal(0, shadow_std, n_users)
        snr = np.clip(snr_mean + shadow, -5, 30)
        if report_delay > 0:
            if buf is None:
                buf = np.repeat(snr[None], report_delay + 1, 0)
            buf[t % (report_delay + 1)] = snr
            if t > 0 and new.any():
                buf[:, new] = snr[new]                    # a new session has no older SNR
            seen = buf[(t + 1) % (report_delay + 1)]      # the SNR of report_delay slots ago
        else:
            seen = snr
        rep = seen + rng.normal(0, snr_report_std, n_users) + bias
        if int_p > 0:
            u_i = rng_i.random(n_users)
            stop = i_on & (u_i < 1.0 / int_len)
            go = ~i_on & (u_i < int_p / (1 - int_p) / int_len)
            i_on = (i_on & ~stop) | go
            inr = rng_i.uniform(*int_inr, n_users)
            i_pen = np.where(go, 10 * np.log10(1 + 10 ** (inr / 10)), i_pen)
            qt, qr = T.idx(snr - np.where(i_on, i_pen, 0.0)), T.idx(rep)
        else:
            qt, qr = T.idx(snr), T.idx(rep)
        rep_tab = T.rep[:, qr].transpose(1, 0, 2, 3)
        u_draw = rng.random(n_users)
        dop = logv[true_g] + rng.normal(0, doppler_std, n_users)      # Doppler-based speed estimate
        slot_pos = t % det_window
        epoch = (t + phase) % max(dmrs_period, 1) == 0

        for p in policies:
            st, sp = pol[p], SPECS[p]
            risk = None
            rt = rep_tab if not sp.get("track") else T.rep[:, T.idx(rep + st["bh"])].transpose(1, 0, 2, 3)
            if sp["kind"] in ("olla", "salad"):
                if sp["dmrs"] == "rule":
                    a_des = rule[guess]
                elif sp["dmrs"] == "doppler":
                    st["vh"] = 0.8 * st["vh"] + 0.2 * dop
                    a_des = rule[np.abs(st["vh"][:, None] - logv[None]).argmin(1)]
                else:
                    a_des = np.full(n_users, min(sp["dmrs"], A - 1))
            elif sp["kind"] == "ts":
                lp = st["logpost"]
                w = np.exp(lp - lp.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
                gs = np.minimum((rng_bl.random(n_users)[:, None] > np.cumsum(w, 1)).sum(1), S - 1)
                tab = rt[rows, gs]
                thr_ts = st["lam"] if sp.get("lam") else np.full(n_users, alpha)
                a_des, m_ts = _select(tab, thr_ts, T.tbs)
            else:
                lp = st["logpost"]
                w = np.exp(lp - lp.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
                plaus = w >= delta
                risk = E.risk_of(w, rt, sp["robust"], delta)
                if widen_up:
                    up = np.eye(S, dtype=bool) | np.eye(S, k=1, dtype=bool)
                    wu = (plaus[:, :, None] & up[None]).any(1)
                    risk = np.where(wu[:, :, None, None], rt, -np.inf).max(1)
                if dmrs_mode == "rrc" and widen:
                    wide = (plaus[:, :, None] & nb[None]).any(1)
                    rw = np.where(wide[:, :, None, None], rep_tab, -np.inf).max(1)
                    a_des, _ = _select(rw, st["lam"], T.tbs)
                else:
                    a_des, _ = _select(risk, st["lam"], T.tbs)

            # which patterns may be used in this slot
            if dmrs_mode == "slot":
                mask = None
            elif dmrs_mode == "dci":
                mask = np.broadcast_to(allowed, (n_users, A))
            else:
                due = st["tapp"] <= t
                st["acur"][due] = st["apend"][due]; st["tapp"][due] = np.inf
                ini = st["init"].copy()
                st["acur"][ini] = a_des[ini]; st["init"][:] = False
                req = epoch & ~ini & (a_des != st["acur"])
                if dmrs_delay <= 0:
                    st["acur"][req] = a_des[req]
                else:
                    st["apend"][req] = a_des[req]; st["tapp"][req] = t + dmrs_delay
                mask = np.arange(A)[None] == st["acur"][:, None]

            if sp["kind"] in ("olla", "salad"):
                if dmrs_mode == "slot":
                    a = a_des
                elif dmrs_mode == "dci":
                    a = to_allowed[a_des]
                else:
                    a = st["acur"].copy()
            if sp["kind"] == "olla":
                okm = thr[a] <= (rep + st["off"])[:, None]
                m = np.where(okm.any(1), M - 1 - okm[:, ::-1].argmax(1), 0)
            elif sp["kind"] == "salad":
                k_E = SAL["k_E"] * alpha / 0.1
                tau = np.clip(alpha + k_E * st["sE"], 1e-4, 1.0)
                nh = np.maximum(st["hc"], 1)
                score = (st["hb"] - st["hn"]).sum(1) / nh
                var = (st["hb"] * (1 - st["hb"])).sum(1) / nh ** 2
                under = (st["hc"] >= SAL["T"]) & (score / np.sqrt(np.maximum(var, 1e-9)) > SAL["rho"])
                probe = under & (rng_bl.random(n_users) < SAL["p_probe"])
                tau = np.where(probe, SAL["tau_probe"], tau)
                g_est = rep + st["sd"]
                bl = 1 - 1 / (1 + np.exp(-(g_est[:, None] - sal_c[a]) / sal_s[a]))
                okm = bl <= tau[:, None]
                m = np.where(okm.any(1), M - 1 - okm[:, ::-1].argmax(1), 0)
                b_used = np.clip(bl[rows, m], 0.01, 0.99)
            elif sp["kind"] == "ts":
                if mask is None:
                    a, m = a_des, m_ts
                else:
                    a, m = _select(np.where(mask[:, :, None], tab, np.inf), thr_ts, T.tbs)
            else:
                rk = risk if mask is None else np.where(mask[:, :, None], risk, np.inf)
                a, m = _select(rk, st["lam"], T.tbs)
                if sp.get("track"):
                    pp = (w * rt[rows, :, a, m]).sum(1)          # predicted BLER of the choice
                if diag:
                    miss = ~plaus[rows, true_g]
                    fb = ~(rk <= st["lam"][:, None, None]).any((1, 2))
                    low = st["lam"] <= 0
                    np.add.at(st["d_miss"], true_g, miss.astype(float))
                    np.add.at(st["d_fb"], true_g, fb.astype(float))
                    np.add.at(st["d_fb_miss"], true_g, (fb & miss).astype(float))
                    np.add.at(st["d_lam0"], true_g, low.astype(float))
                    np.add.at(st["d_lam0_miss"], true_g, (low & miss).astype(float))
                    ok = ~miss & ~fb                       # Theorem 2's slots: true group plausible, pair under threshold
                    st["d_pt"] += T.true[true_g, qt, a, m][ok].sum()
                    st["d_r"] += rk[rows, a, m][ok].sum(); st["d_n"] += ok.sum()
            p_fail = T.true[true_g, qt, a, m]
            fail = (u_draw < p_fail).astype(float)
            np.add.at(st["g_err"], true_g, fail)
            np.add.at(st["g_n"], true_g, 1.0)
            np.add.at(st["g_bits"], true_g, (1 - fail) * T.tbs[a, m])
            np.add.at(st["g_dmrs"], true_g, T.dmrs_sym[a])
            st["su_err"][rows, true_g] += fail; st["su_n"][rows, true_g] += 1
            if harq_delay > 0:                       # HARQ outcome known only harq_delay slots later
                Q = st.setdefault("q", [])
                Q.append((fail, a, m, rt, dop, slot_pos, b_used if sp["kind"] == "salad" else None,
                          pp if sp.get("track") else None, start.copy()))
                if len(Q) <= harq_delay:
                    continue
                fail, a, m, rt_d, dop_d, slot_d, b_used, pp, st0 = Q.pop(0)
                ok_u = st0 == start                  # drop outcomes of a session that has since ended
            else:
                rt_d, dop_d, slot_d, ok_u = rt, dop, slot_pos, None
            V = (lambda x: x) if ok_u is None else (lambda x: np.where(ok_u.reshape((-1,) + (1,) * (np.ndim(x) - 1)), x, 0.0))
            if sp["kind"] == "olla":
                st["off"] += V(np.where(fail > 0, -step_down, step_up))
                if bl_det > 0:
                    st["nack"][:, slot_d] = V(fail)
                    bb = st["nack"].sum(1) >= det_k
                    st["off"][bb] -= bl_det; st["nack"][bb] = 0.0
                continue
            if sp["kind"] == "salad":
                st["sd"] += V(SAL["eps"] / np.clip(sal_s[a, m], 0.5, 10) * (b_used - fail))
                st["sE"] += V(alpha - fail)
                st["hb"] = np.roll(st["hb"], 1, 1); st["hn"] = np.roll(st["hn"], 1, 1)
                st["hb"][:, 0] = b_used; st["hn"][:, 0] = fail
                st["hc"] = np.minimum(st["hc"] + 1, SAL["T"])
                if bl_det > 0:
                    st["nack"][:, slot_d] = V(fail)
                    bb = st["nack"].sum(1) >= det_k
                    st["sd"][bb] -= bl_det; st["nack"][bb] = 0.0
                continue
            if sp["kind"] != "ts" or sp.get("lam"):
                st["lam"] = np.minimum(st["lam"] + V(eta * (alpha - fail)), 1.0)
            if sp.get("track") == "user":
                st["bh"] = np.clip(st["bh"] + track_step * V(pp - fail), -10, 10)
            elif sp.get("track") == "cell":
                st["bh"][:] = np.clip(st["bh"][0] + track_step_cell * V(pp - fail).mean(), -10, 10)
            lik = np.clip(rt_d[rows, :, a, m], 1e-3, 1 - 1e-3)
            ll = np.where(fail[:, None] > 0, np.log(lik), np.log1p(-lik))
            if sp["doppler"]:
                has = (T.dmrs_sym[a] >= 2)[:, None]
                ll = ll + np.where(has, -0.5 * ((dop_d[:, None] - logv[None]) / doppler_std) ** 2, 0.0)
            st["logpost"] = forget * st["logpost"] + (1 - forget) * st["logprior"] + V(ll)
            if sp["detector"]:
                st["nack"][:, slot_d] = V(fail)
                burst = st["nack"].sum(1) >= det_k
                if burst.any():
                    st["logpost"][burst] = np.log(1.0 / S)
                    lb = st["lam"][burst]
                    st["lam"][burst] = np.where(lb > 0, lb * reset_factor, lb)
                    st["nack"][burst] = 0.0
            if trace_user is not None and p == policies[0]:
                u = trace_user
                TRACE.append(dict(t=t, group=int(true_g[u]), snr=float(snr[u]), a=int(a[u]), m=int(m[u]),
                                  fail=int(fail[u]), lam=float(st["lam"][u]),
                                  burst=bool(sp["detector"] and burst[u]),
                                  **{f"w{g}": float(w[u, g]) for g in range(S)}))

    for p in policies:
        close_sessions(p, rows)
    out = []
    names = [f"{int(v)}kmh" for v in speeds]
    for p in policies:
        st = pol[p]
        for gi, name in enumerate(names):
            n = max(st["g_n"][gi], 1)
            out.append(dict(policy=p, group=name, bler=st["g_err"][gi] / n,
                            goodput_kbit_per_slot=st["g_bits"][gi] / n / 1e3, dmrs_symbols=st["g_dmrs"][gi] / n,
                            n=st["g_n"][gi], err=st["g_err"][gi]))
        n = st["g_n"].sum()
        r = dict(policy=p, group="all", bler=st["g_err"].sum() / n,
                 goodput_kbit_per_slot=st["g_bits"].sum() / n / 1e3, dmrs_symbols=st["g_dmrs"].sum() / n,
                 n=n, err=st["g_err"].sum(),
                 worst_group_bler=max(st["g_err"][g] / max(st["g_n"][g], 1) for g in range(S)))
        if diag and SPECS[p]["kind"] == "epic":
            gn = np.maximum(st["g_n"], 1)
            r.update(max_implausible=(st["d_miss"] / gn).max(), max_fallback=(st["d_fb"] / gn).max(),
                     max_fallback_implausible=(st["d_fb_miss"] / gn).max(),
                     max_lam_nonpos=(st["d_lam0"] / gn).max(),
                     max_lam_nonpos_implausible=(st["d_lam0_miss"] / gn).max(),
                     score_ratio=st["d_pt"] / max(st["d_r"], 1e-12), score_slots=st["d_n"] / n)
        if session_log:
            lg = np.concatenate(st["log"]) if st["log"] else np.zeros((0, 5), np.int32)
            r["sessions"] = lg[np.lexsort((lg[:, 1], lg[:, 0]))]      # (user, start, group, errors, slots), in time order per user
        out.append(r)
    return out

# ---------- running many simulations, cached on Drive, on all CPU cores ----------
_TAB = {}


def tables(grid_path, std=1.0):
    if (grid_path, std) not in _TAB:
        _TAB[(grid_path, std)] = Tables(grid_path, std)
    return _TAB[(grid_path, std)]


def _job(job):
    path, grid_path, args = job
    return ckpt.cached(path, lambda: pd.DataFrame(run(tables(grid_path), **args)))


def runs(grid_path, arg_list, cache_dir, tag="rev", workers=None):
    """One cached simulation per entry of arg_list; returns their DataFrames, in order."""
    jobs = [(os.path.join(cache_dir, "%s_%s.pkl" % (tag, ckpt.key(grid=os.path.basename(grid_path), **a))),
             grid_path, a) for a in arg_list]
    todo = [j for j in jobs if not os.path.exists(j[0])]
    workers = workers or os.cpu_count() or 1
    if len(todo) > 1 and workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(workers, len(todo))) as pool:
            for _ in pool.imap_unordered(_job, todo):
                pass
    out = []
    for j, a in zip(jobs, arg_list):
        d = _job(j).copy(); d["seed"] = a.get("seed", 0); out.append(d)
    return out


def summarize(frames, label=None, alpha=None):
    """Per policy: worst group (by mean BLER over seeds) with a 95% CI, goodput and DM-RS use.
    Groups are the speed groups (names with 'kmh'); with alpha, also a verdict per policy:
    'meets' if every group's upper 95% limit is <= alpha, 'misses' if some group's lower
    limit is > alpha, else 'not resolved'."""
    d = pd.concat(frames, ignore_index=True)
    rows = []
    for p, dp in d.groupby("policy", sort=False):
        g = dp[dp.group.astype(str).str.contains("kmh")].groupby("group")["bler"]
        mean, k = g.mean(), g.count()
        ci = 1.96 * g.std(ddof=1) / np.sqrt(k) if k.min() > 1 else 0 * mean
        wg = mean.idxmax()
        al = dp[dp.group == "all"]
        r = dict(policy=p, worst_group=wg, worst_bler=mean[wg], worst_ci=float(ci[wg]) if k.min() > 1 else np.nan,
                 max_upper=float((mean + ci).max()), max_lower=float((mean - ci).max()),
                 goodput=al.goodput_kbit_per_slot.mean(),
                 goodput_ci=1.96 * al.goodput_kbit_per_slot.std(ddof=1) / np.sqrt(len(al)) if len(al) > 1 else np.nan,
                 dmrs_symbols=al.dmrs_symbols.mean(), seeds=len(al))
        if alpha is not None:
            r["verdict"] = ("meets" if r["max_upper"] <= alpha else "misses" if r["max_lower"] > alpha
                            else "not resolved")
        for c in ["max_implausible", "max_fallback", "max_fallback_implausible", "max_lam_nonpos",
                  "max_lam_nonpos_implausible", "score_ratio"]:
            if c in al and al[c].notna().any():
                r[c] = al[c].mean()
        if label:
            r.update(label)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------- point 4: sessions as samples, with a bound that does not need i.i.d. ----------
def betting_ucb(x, delta, n0, c=0.5):
    """Upper confidence bound on the common conditional mean m of x_1, ..., x_n in [0, 1]
    (E[x_i | x_1..x_{i-1}] = m for every i; the count n may be a stopping time).
    Predictable plug-in empirical-Bernstein bound of Waudby-Smith and Ramdas (JRSSB 2024),
    one-sided, with bets tuned for about n0 samples (any fixed n0 is valid)."""
    x = np.asarray(x, float); n = len(x)
    if n < 2:
        return 1.0
    i = np.arange(1, n + 1)
    cs = np.concatenate([[0.0], np.cumsum(x)])[:-1]                  # sum of x_1..x_{i-1}
    mu_prev = (0.5 + cs) / i                                          # mu_hat_{i-1}
    mu_hat = (0.5 + np.cumsum(x)) / (i + 1)                           # mu_hat_i
    dev = np.concatenate([[0.0], np.cumsum((x - mu_hat) ** 2)])[:-1]
    var_prev = (0.25 + dev) / i                                       # sigma_hat^2_{i-1}
    L = np.log(1 / delta)
    lam = np.minimum(np.sqrt(2 * L / (var_prev * n0)), c)
    v = 4 * (x - mu_prev) ** 2
    psi = (-np.log1p(-lam) - lam) / 4
    return float((lam * x).sum() / lam.sum() + (L + (v * psi).sum()) / lam.sum())


def session_bound(logs, alpha, N, delta, names, n_users, n_seeds, n_slots, mean_session=100):
    """Per group: upper bound on E[Y], Y = (errors - alpha * slots) / N, from session logs
    (one log per seed, each sorted by user and start time), and the same in BLER units."""
    out = []
    for gi, g in enumerate(names):
        rows = [lg[lg[:, 2] == gi] for lg in logs]
        e = np.concatenate([r[:, 3] for r in rows]).astype(float); n = np.concatenate([r[:, 4] for r in rows]).astype(float)
        y = (e - alpha * n) / N
        n0 = n_users * n_seeds * (1 + (n_slots - N) / mean_session) / len(names)      # planned count: fixed in advance
        u = betting_ucb(y + alpha, delta, n0) - alpha
        out.append(dict(group=g, sessions=len(y), ucb_y=u, ucb_bler=alpha + u * N / max(n.mean(), 1),
                        slot_bler=e.sum() / max(n.sum(), 1)))
    return pd.DataFrame(out)


def certify_sessions(grid_path, alpha, cache_dir, calib_seeds=range(16), n_users=1000, n_slots=2000, N=MS,
                     eta_mult=(0.25, 1.0, 2.5), lam0_mult=(0.25, 0.5, 0.75, 1.0), resets=(0.5, 0.8),
                     delta_ltt=0.05, configs=None, log=print, policy=EPIC, **kw):
    """Stage-5a grid; each calibration session that starts by slot n_slots - N is one sample, in time order."""
    T = tables(grid_path)
    names = [f"{int(v)}kmh" for v in T.cfg["speeds_kmh"]]
    if configs is None:
        configs = list(itertools.product([round(alpha * m, 6) for m in eta_mult],
                                         [round(alpha * m, 6) for m in lam0_mult], resets))
    K, S = len(configs), len(names); d_each = delta_ltt / (K * S)
    rows = []
    for i, (eta, l0, rf) in enumerate(configs):
        args = [dict(alpha=alpha, n_users=n_users, n_slots=n_slots, max_session=N, session_log=True, seed=1000 + s,
                     policies=[policy], eta=eta, robust_lam0=l0, reset_factor=rf, **kw) for s in calib_seeds]
        fr = [f[f.group == "all"].iloc[0] for f in runs(grid_path, args, cache_dir, "sess")]
        b = session_bound([f["sessions"] for f in fr], alpha, N, d_each, names, n_users, len(calib_seeds), n_slots)
        rows.append(dict(eta=eta, lam0=l0, reset_factor=rf, worst_slot_bler=b.slot_bler.max(),
                         worst_ucb_bler=b.ucb_bler.max(), worst_ucb_y=b.ucb_y.max(),
                         worst_speed=b.group[b.ucb_bler.idxmax()], min_sessions=int(b.sessions.min()),
                         goodput=float(np.mean([f.goodput_kbit_per_slot for f in fr]))))
        log(f"config {i + 1}/{K}: eta={eta} lam0={l0} reset={rf}: bound {rows[-1]['worst_ucb_bler']:.4f}, "
            f"goodput {rows[-1]['goodput']:.2f}")
    df = pd.DataFrame(rows)
    ok = df[df.worst_ucb_y <= 0]
    best = (ok if len(ok) else df.nsmallest(1, "worst_ucb_y")).sort_values("goodput").iloc[-1]
    return df, dict(eta=float(best.eta), robust_lam0=float(best.lam0), reset_factor=float(best.reset_factor)), len(ok) > 0


# ---------- point 6: report bias and delay ----------
BIAS_CONDITIONS = [
    ("nominal", {}),
    ("bias -3 dB", dict(report_bias=-3.0)), ("bias -1.5 dB", dict(report_bias=-1.5)),
    ("bias +1.5 dB", dict(report_bias=1.5)), ("bias +3 dB", dict(report_bias=3.0)),
    ("bias spread 2 dB", dict(bias_spread=2.0)),
    ("bias +1.5 dB, spread 2 dB", dict(report_bias=1.5, bias_spread=2.0)),
    ("delay 4 slots (2 ms)", dict(report_delay=4)), ("delay 10 slots (5 ms)", dict(report_delay=10)),
    ("delay 20 slots (10 ms)", dict(report_delay=20)), ("delay 40 slots (20 ms)", dict(report_delay=40)),
    ("bias +1.5 dB, delay 10 slots", dict(report_bias=1.5, report_delay=10)),
]


def _common(alpha, cert, sal, seed, policies=BASE, **extra):
    return dict(alpha=alpha, n_users=1000, n_slots=2000, seed=seed, policies=list(policies), salad=sal,
                diag=True, **cert, **extra)


def bias_delay(grid_path, alpha, cert, sal, cache_dir, seeds=range(5), conditions=BIAS_CONDITIONS, log=print):
    out = []
    for name, extra in conditions:
        fr = runs(grid_path, [_common(alpha, cert, sal, s, **extra) for s in seeds], cache_dir)
        out.append(summarize(fr, dict(condition=name), alpha)); log(f"{name}: done")
    return pd.concat(out, ignore_index=True)


# ---------- point 8: DM-RS switching cadence ----------
def cadence(grid_path, alpha, cert, sal, cache_dir, seeds=range(5), calib_seeds=range(1000, 1004),
            periods=(20, 100, 400), delay=20, log=print):
    out, pairs = [], list(itertools.combinations(range(4), 2))
    fr = runs(grid_path, [_common(alpha, cert, sal, s) for s in seeds], cache_dir)
    out.append(summarize(fr, dict(condition="per slot (paper)"), alpha))
    # two preconfigured patterns, switched per slot by DCI: the pair is picked on calibration seeds
    cal = []
    for pr in pairs:
        fr = runs(grid_path, [_common(alpha, cert, sal, s, policies=[EPIC], dmrs_mode="dci", dmrs_set=pr)
                              for s in calib_seeds], cache_dir)
        sm = summarize(fr).iloc[0]; cal.append(dict(pair=pr, worst=sm.worst_bler, goodput=sm.goodput))
    cal = pd.DataFrame(cal)
    ok = cal[cal.worst <= alpha]
    pick = tuple(int(x) for x in (ok if len(ok) else cal.nsmallest(1, "worst")).sort_values("goodput").iloc[-1].pair)
    log(f"DCI pair picked on calibration seeds: {pick}")
    fr = runs(grid_path, [_common(alpha, cert, sal, s, dmrs_mode="dci", dmrs_set=pick) for s in seeds], cache_dir)
    out.append(summarize(fr, dict(condition=f"2 configs by DCI {pick}"), alpha))
    for pr in pairs:                                     # every pair, EPIC-A only, for the supplement
        fr = runs(grid_path, [_common(alpha, cert, sal, s, policies=[EPIC], dmrs_mode="dci", dmrs_set=pr)
                              for s in seeds], cache_dir)
        out.append(summarize(fr, dict(condition=f"DCI pair {pr} (EPIC-A only)"), alpha))
    for P in periods:
        ms = P / 2
        fr = runs(grid_path, [_common(alpha, cert, sal, s, dmrs_mode="rrc", dmrs_period=P, dmrs_delay=delay)
                              for s in seeds], cache_dir)
        out.append(summarize(fr, dict(condition=f"RRC every {ms:g} ms, {delay / 2:g} ms delay"), alpha))
        fr = runs(grid_path, [_common(alpha, cert, sal, s, policies=[EPIC], dmrs_mode="rrc", dmrs_period=P,
                                      dmrs_delay=delay, widen=True) for s in seeds], cache_dir)
        out.append(summarize(fr, dict(condition=f"RRC every {ms:g} ms, {delay / 2:g} ms delay, widened"), alpha))
        log(f"RRC period {P} slots: done")
    return pd.concat(out, ignore_index=True), cal


# ---------- point 7: baselines tuned to the same worst-group BLER ----------
ALPHA_GRID = (0.1, 0.07, 0.05, 0.035, 0.025, 0.018, 0.012, 0.01, 0.007, 0.005, 0.0035, 0.0025,
              0.0018, 0.0012, 0.0008, 0.0005)
EPIC_GRID = (0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.0025)


def epic_settings(a):
    """EPIC-A settings scaled to a target a, following the certified pattern (Table II)."""
    return dict(eta=a / 4, robust_lam0=a if a >= 0.05 else 0.75 * a, reset_factor=0.5 if a >= 0.05 else 0.8)


def frontier(grid_path, sal, cache_dir, seeds=range(5), calib_seeds=range(1000, 1003), log=print):
    """Every baseline run with internal target a' over ALPHA_GRID (calibration and test seeds),
    and EPIC-A over EPIC_GRID (test seeds)."""
    rows = []
    for ap in ALPHA_GRID:
        for kind, ss in (("calibration", calib_seeds), ("test", seeds)):
            fr = runs(grid_path, [dict(alpha=ap, n_users=1000, n_slots=2000, seed=s, policies=BASELINES, salad=sal)
                                  for s in ss], cache_dir)
            rows.append(summarize(fr, dict(internal_target=ap, split=kind)))
        log(f"baselines at internal target {ap}: done")
    for a in EPIC_GRID:
        fr = runs(grid_path, [dict(alpha=a, n_users=1000, n_slots=2000, seed=s, policies=[EPIC], **epic_settings(a))
                              for s in seeds], cache_dir)
        rows.append(summarize(fr, dict(internal_target=a, split="test")))
    return pd.concat(rows, ignore_index=True)


def equal_reliability(fro, alpha):
    """For each baseline: the largest internal target whose calibration worst group meets alpha,
    and its test result."""
    out = []
    for p in BASELINES:
        c = fro[(fro.policy == p) & (fro.split == "calibration")]
        ok = c[c.worst_bler <= alpha]
        if not len(ok):
            out.append(dict(policy=p, internal_target=np.nan, worst_bler=np.nan, worst_ci=np.nan, max_upper=np.nan,
                            goodput=np.nan, dmrs_symbols=np.nan)); continue
        ap = ok.internal_target.max()
        tr = fro[(fro.policy == p) & (fro.split == "test") & (fro.internal_target == ap)].iloc[0]
        out.append(dict(policy=p, internal_target=ap, worst_bler=tr.worst_bler, worst_ci=tr.worst_ci,
                        max_upper=tr.max_upper, goodput=tr.goodput, dmrs_symbols=tr.dmrs_symbols))
    return pd.DataFrame(out)


def goodput_at(fro, policy, target_bler):
    """Goodput of a policy at a given worst-group BLER, read off its test frontier (best goodput
    among the runs whose worst group is at or below target_bler); NaN if none is."""
    f = fro[(fro.policy == policy) & (fro.split == "test") & (fro.worst_bler <= target_bler)]
    return float(f.goodput.max()) if len(f) else np.nan

TRACE = []
SPECS.update({
    "EPIC-A - robust score":  dict(kind="epic", prior="tempered", robust=False, detector=True, doppler=True),
})

SPECS.update({
    "Posterior TS + LTT":           dict(kind="ts", prior="flat", robust=False, detector=True, doppler=True, lam=True),
    "EPIC-A + cell bias tracker":   dict(kind="epic", prior="tempered", robust=True, detector=True, doppler=True, track="cell"),
    "EPIC-A + user bias tracker":   dict(kind="epic", prior="tempered", robust=True, detector=True, doppler=True, track="user"),
})

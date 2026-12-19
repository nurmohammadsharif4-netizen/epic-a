"""EPIC-A simulator: OLLA, EPIC-A3 (+ Doppler), SALAD and joint Thompson sampling."""
import numpy as np
import pandas as pd
from epic_a2 import Tables, guess_confusion, _select

SPECS = {
    "OLLA-dmrs3":        dict(kind="olla", dmrs=3),
    "OLLA-speed-rule":   dict(kind="olla", dmrs="rule"),
    "EPIC-A2 (no map)":  dict(kind="epic", prior="flat", robust=False, detector=False, doppler=False),
    "EPIC-A2":           dict(kind="epic", prior="map", robust=False, detector=False, doppler=False),
    "EPIC-A3 (no map)":  dict(kind="epic", prior="flat", robust=True, detector=True, doppler=False),
    "EPIC-A3":           dict(kind="epic", prior="tempered", robust=True, detector=True, doppler=False),
    "EPIC-A3 (no detector)": dict(kind="epic", prior="tempered", robust=True, detector=False, doppler=False),
    "EPIC-A3 (no robust)":   dict(kind="epic", prior="tempered", robust=False, detector=True, doppler=False),
    "EPIC-A3 + Doppler": dict(kind="epic", prior="tempered", robust=True, detector=True, doppler=True),
    # recent baselines (Part 3)
    "SALAD-dmrs3":       dict(kind="salad", dmrs=3),
    "SALAD + speed-rule DM-RS": dict(kind="salad", dmrs="rule"),
    "Joint Thompson sampling": dict(kind="ts", prior="flat", robust=False, detector=False, doppler=True),
}
BASELINES_2025 = ["SALAD-dmrs3", "SALAD + speed-rule DM-RS", "Joint Thompson sampling"]

# SALAD (Wiesmayr et al., NVIDIA, arXiv 2510.05784): default parameters of its Table III
SALAD = dict(eps=1.0, rho=0.25, T=15, p_probe=0.15, tau_probe=0.999, k_E=0.01)


def logistic_fit(T, ref_group=0):
    """SALAD's BLER model, 1 - BLER = sigmoid((snr - c) / s), fitted per (DM-RS, MCS)."""
    A, M = T.A, T.M
    c = np.zeros((A, M)); sc = np.ones((A, M))
    for a in range(A):
        for m in range(M):
            b = np.clip(T.true[ref_group, :, a, m], 1e-4, 1 - 1e-4)
            k = (b > 0.01) & (b < 0.99)
            if k.sum() >= 2:
                y = np.log((1 - b[k]) / b[k]); X = np.stack([T.snr[k], np.ones(k.sum())], 1)
                w1, w0 = np.linalg.lstsq(X, y, rcond=None)[0]
                sc[a, m] = 1 / max(w1, 1e-3); c[a, m] = -w0 * sc[a, m]
            else:
                i = np.argmin(np.abs(b - 0.5)); c[a, m] = T.snr[i]; sc[a, m] = 1.0
    return c, np.clip(sc, 0.5, 10)


POLICIES = list(SPECS)
TRACE = []


def risk_of(w, rep_tab, robust, delta=0.05):
    if robust:
        masked = np.where((w >= delta)[:, :, None, None], rep_tab, -np.inf)
        return masked.max(1)
    return np.einsum("ug,ugam->uam", w, rep_tab)


def crc_lambda(T, prior_rows, alpha, robust, snr_range, snr_report_std, rng,
               n_cal=4000, lam_grid=np.linspace(0.0, 0.5, 101)):
    S = T.S
    out = np.zeros(S)
    for j in range(S):
        p = prior_rows[j]
        true_g = rng.choice(S, n_cal, p=p)
        snr = rng.uniform(*snr_range, n_cal)
        rep = snr + rng.normal(0, snr_report_std, n_cal)
        rep_tab = T.rep[:, T.idx(rep)].transpose(1, 0, 2, 3)
        risk = risk_of(np.repeat(p[None], n_cal, 0), rep_tab, robust)
        u_ = rng.random(n_cal)
        best = 0.0
        for lam in lam_grid:
            a, m = _select(risk, np.full(n_cal, lam), T.tbs)
            loss = (u_ < T.true[true_g, T.idx(snr), a, m]).mean()
            if n_cal / (n_cal + 1) * loss + 1 / (n_cal + 1) <= alpha:
                best = lam
        out[j] = best
    return out


def run(T, alpha=0.10, n_users=1000, n_slots=2000, p_wrong=0.2, mean_session=100,
        p_speed_change=1 / 200, forget=0.98, snr_report_std=1.0, eta=0.02,
        snr_mean_range=(3, 25), shadow_std=2.0, shadow_corr=0.98,
        det_window=10, det_k=3, doppler_std=0.4, seed=0, policies=POLICIES,
        delta=0.05, reset_factor=0.5, robust_lam0=None, lam_floor=None, trace_p=0.0,
        max_session=None, keep_sessions=False, salad=None):
    SAL = dict(SALAD, **(salad or {}))
    rng = np.random.default_rng(seed)
    rng_trace = np.random.default_rng(seed + 777)
    TRACE.clear()
    S, A, M = T.S, T.A, T.M
    speeds = np.array(T.cfg["speeds_kmh"], float)
    logv = np.log(speeds)
    C = guess_confusion(S, p_wrong)
    priors = {"map": C.T / C.T.sum(1, keepdims=True), "flat": np.full((S, S), 1.0 / S)}
    priors["tempered"] = 0.5 * priors["map"] + 0.5 * priors["flat"]
    lam0 = {}
    for name in policies:
        sp = SPECS[name]
        if sp["kind"] == "epic":
            key = (sp["prior"], sp["robust"])
            if key not in lam0:
                if sp["robust"]:
                    lam0[key] = np.full(S, alpha if robust_lam0 is None else robust_lam0)
                else:
                    lam0[key] = crc_lambda(T, priors[sp["prior"]], alpha, False, snr_mean_range,
                                           snr_report_std, np.random.default_rng(seed + 99))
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

    true_g = rng.integers(0, S, n_users)
    guess = np.array([rng.choice(S, p=C[g]) for g in true_g])
    snr_mean = rng.uniform(*snr_mean_range, n_users)
    shadow = rng.normal(0, shadow_std, n_users)

    pol = {p: dict(off=np.zeros(n_users), lam=np.zeros(n_users),
                   logprior=np.zeros((n_users, S)), logpost=np.zeros((n_users, S)),
                   nack=np.zeros((n_users, det_window)),
                   sess_err=np.zeros(n_users), sess_len=np.zeros(n_users),
                   g_err=np.zeros(S), g_n=np.zeros(S), g_bits=np.zeros(S), g_dmrs=np.zeros(S),
                   sess_total=0, sess_bad=0, resets=0,
                   su_err=np.zeros((n_users, S)), su_n=np.zeros((n_users, S)),
                   gs_sum=np.zeros(S), gs_cnt=np.zeros(S), gs_y=np.zeros(S), gs_y2=np.zeros(S), raw=[],
                   g_miss=np.zeros(S), g_fb=np.zeros(S),
                   sd=np.zeros(n_users), sE=np.zeros(n_users), hb=np.zeros((n_users, SAL["T"])),
                   hn=np.zeros((n_users, SAL["T"])), hc=np.zeros(n_users)) for p in policies}
    if any(SPECS[p]["kind"] == "salad" for p in policies):
        sal_c, sal_s = logistic_fit(T)
    rng_bl = np.random.default_rng(seed + 555)

    ycap = float(max_session or n_slots)
    age = np.zeros(n_users)

    def close_sessions(p, idx):
        st = pol[p]
        e, n = st["su_err"][idx], st["su_n"][idx]
        has = n > 0
        st["gs_sum"] += np.where(has, e / np.maximum(n, 1), 0).sum(0)
        st["gs_cnt"] += has.sum(0)
        y = np.where(has, (e - alpha * n) / ycap, 0.0)
        st["gs_y"] += y.sum(0); st["gs_y2"] += (y ** 2).sum(0)
        if keep_sessions:
            r, g = np.nonzero(has)
            st["raw"].append(np.stack([g, e[r, g], n[r, g]], 1).astype(np.int16))
        st["su_err"][idx] = 0.0; st["su_n"][idx] = 0.0

    def fresh(p, idx):
        st, sp = pol[p], SPECS[p]
        st["off"][idx] = 0.0
        st["sess_err"][idx] = 0.0
        st["sess_len"][idx] = 0.0
        st["nack"][idx] = 0.0
        if sp["kind"] == "salad":
            st["sd"][idx] = 0.0; st["sE"][idx] = 0.0; st["hb"][idx] = 0.0; st["hn"][idx] = 0.0; st["hc"][idx] = 0
        if sp["kind"] == "ts":
            st["logprior"][idx] = np.log(1.0 / S); st["logpost"][idx] = np.log(1.0 / S)
        if sp["kind"] == "epic":
            st["lam"][idx] = lam0[(sp["prior"], sp["robust"])][guess[idx]]
            st["logprior"][idx] = np.log(priors[sp["prior"]][guess[idx]] + 1e-12)
            st["logpost"][idx] = st["logprior"][idx]

    for p in policies:
        fresh(p, rows)

    for t in range(n_slots):
        new = rng.random(n_users) < 1.0 / mean_session
        if max_session:
            new |= age >= max_session
        age = np.where(new, 0, age) + 1
        if new.any():
            for p in policies:
                st = pol[p]
                done = new & (st["sess_len"] >= 30)
                st["sess_total"] += int(done.sum())
                st["sess_bad"] += int((st["sess_err"][done] / st["sess_len"][done] > alpha + 0.05).sum())
            for p in policies:
                close_sessions(p, np.where(new)[0])
            k = int(new.sum())
            true_g[new] = rng.integers(0, S, k)
            guess[new] = np.array([rng.choice(S, p=C[g]) for g in true_g[new]])
            snr_mean[new] = rng.uniform(*snr_mean_range, k)
            shadow[new] = rng.normal(0, shadow_std, k)
            for p in policies:
                fresh(p, np.where(new)[0])
        ch = rng.random(n_users) < p_speed_change
        if ch.any():
            true_g[ch] = np.clip(true_g[ch] + rng.choice([-1, 1], ch.sum()), 0, S - 1)

        shadow = shadow_corr * shadow + np.sqrt(1 - shadow_corr ** 2) * rng.normal(0, shadow_std, n_users)
        snr = np.clip(snr_mean + shadow, -5, 30)
        rep = snr + rng.normal(0, snr_report_std, n_users)
        qt, qr = T.idx(snr), T.idx(rep)
        rep_tab = T.rep[:, qr].transpose(1, 0, 2, 3)
        u_draw = rng.random(n_users)
        dop = logv[true_g] + rng.normal(0, doppler_std, n_users)
        slot_pos = t % det_window

        for p in policies:
            st, sp = pol[p], SPECS[p]
            if sp["kind"] == "olla":
                a = rule[guess] if sp["dmrs"] == "rule" else np.full(n_users, min(sp["dmrs"], A - 1))
                okm = thr[a] <= (rep + st["off"])[:, None]
                m = np.where(okm.any(1), M - 1 - okm[:, ::-1].argmax(1), 0)
            elif sp["kind"] == "salad":
                a = rule[guess] if sp["dmrs"] == "rule" else np.full(n_users, min(sp["dmrs"], A - 1))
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
                lp = st["logpost"]
                w = np.exp(lp - lp.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
                gs = np.minimum((rng_bl.random(n_users)[:, None] > np.cumsum(w, 1)).sum(1), S - 1)
                a, m = _select(rep_tab[rows, gs], np.full(n_users, alpha), T.tbs)
            else:
                lp = st["logpost"]
                w = np.exp(lp - lp.max(1, keepdims=True))
                w /= w.sum(1, keepdims=True)
                risk = risk_of(w, rep_tab, sp["robust"], delta)
                a, m = _select(risk, st["lam"], T.tbs)
                fb = ~(risk <= st["lam"][:, None, None]).any((1, 2))
                np.add.at(st["g_fb"], true_g, fb.astype(float))
                np.add.at(st["g_miss"], true_g, (w[rows, true_g] < delta).astype(float))
            p_fail = T.true[true_g, qt, a, m]
            fail = (u_draw < p_fail).astype(float)
            if trace_p > 0 and sp["kind"] == "epic":
                pick = rng_trace.random(n_users) < trace_p
                TRACE.append(pd.DataFrame(dict(policy=p, group=true_g[pick], snr=snr[pick], a=a[pick],
                                               m=m[pick], p_pred=p_fail[pick])))
            np.add.at(st["g_err"], true_g, fail)
            np.add.at(st["g_n"], true_g, 1.0)
            np.add.at(st["g_bits"], true_g, (1 - fail) * T.tbs[a, m])
            np.add.at(st["g_dmrs"], true_g, T.dmrs_sym[a])
            st["su_err"][rows, true_g] += fail; st["su_n"][rows, true_g] += 1
            st["sess_err"] += fail
            st["sess_len"] += 1
            if sp["kind"] == "olla":
                st["off"] += np.where(fail > 0, -step_down, step_up)
                continue
            if sp["kind"] == "salad":
                st["sd"] += SAL["eps"] / np.clip(sal_s[a, m], 0.5, 10) * (b_used - fail)
                st["sE"] += alpha - fail
                st["hb"] = np.roll(st["hb"], 1, 1); st["hn"] = np.roll(st["hn"], 1, 1)
                st["hb"][:, 0] = b_used; st["hn"][:, 0] = fail
                st["hc"] = np.minimum(st["hc"] + 1, SAL["T"])
                continue
            if sp["kind"] != "ts":
                st["lam"] = np.minimum(st["lam"] + eta * (alpha - fail), 1.0)
            if lam_floor is not None:
                st["lam"] = np.maximum(st["lam"], lam_floor)
            lik = np.clip(rep_tab[rows, :, a, m], 1e-3, 1 - 1e-3)
            ll = np.where(fail[:, None] > 0, np.log(lik), np.log1p(-lik))
            if sp["doppler"]:
                has = (T.dmrs_sym[a] >= 2)[:, None]
                ll = ll + np.where(has, -0.5 * ((dop[:, None] - logv[None]) / doppler_std) ** 2, 0.0)
            st["logpost"] = forget * st["logpost"] + (1 - forget) * st["logprior"] + ll
            if sp["detector"]:
                st["nack"][:, slot_pos] = fail
                burst = st["nack"].sum(1) >= det_k
                if burst.any():
                    st["resets"] += int(burst.sum())
                    st["logpost"][burst] = np.log(1.0 / S)
                    lb = st["lam"][burst]
                    st["lam"][burst] = np.where(lb > 0, lb * reset_factor, lb)
                    st["nack"][burst] = 0.0

    for p in policies:
        close_sessions(p, rows)
    out = []
    for p in policies:
        st = pol[p]
        for gi, v in enumerate(T.cfg["speeds_kmh"]):
            n = max(st["g_n"][gi], 1)
            out.append(dict(policy=p, group=f"{v}kmh", bler=st["g_err"][gi] / n,
                            goodput_kbit_per_slot=st["g_bits"][gi] / n / 1e3,
                            dmrs_symbols=st["g_dmrs"][gi] / n))
        n = st["g_n"].sum()
        out.append(dict(policy=p, group="all", bler=st["g_err"].sum() / n,
                        goodput_kbit_per_slot=st["g_bits"].sum() / n / 1e3,
                        dmrs_symbols=st["g_dmrs"].sum() / n,
                        worst_group_bler=max(st["g_err"][g] / max(st["g_n"][g], 1) for g in range(S)),
                        max_miss=max(st["g_miss"][g] / max(st["g_n"][g], 1) for g in range(S)),
                        max_fallback=max(st["g_fb"][g] / max(st["g_n"][g], 1) for g in range(S))))
    return out


def fmt(mean, ci, col, order, groups, digits=3):
    m = mean[col].unstack("group").reindex(index=order, columns=groups)
    c = ci[col].unstack("group").reindex(index=order, columns=groups)
    return m.round(digits).astype(str) + " ± " + c.round(digits).astype(str)

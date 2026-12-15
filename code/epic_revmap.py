"""EPIC-A revision, point 3: certify EPIC-A on the ray-traced maps (DeepMIMO, WAIR-D).

run() is epic_a3b.run for the EPIC-A policies only (same random stream, same
numbers), plus a session cap (max_session) and the session log that the
certificate needs (see epic_rev.run). On the maps a user keeps its position,
and so its LoS/NLoS profile, for the whole session; only its speed changes.
All users run one setting: the one certified on TDL-D (Table II).
"""
import os
import numpy as np
import pandas as pd
import ckpt
import epic_rev as R
from epic_a2 import guess_confusion, _select
from epic_a3c import risk_of
from epic_a3b import Joint, load_maps, SPECS

EPIC_MAP = "EPIC (speed hint + RT map)"


def run(T, maps, alpha=0.10, n_users=1000, n_slots=2000, p_wrong=0.2, mean_session=100,
        p_speed_change=1 / 200, forget=0.98, snr_report_std=1.0, eta=0.02,
        shadow_std=2.0, shadow_corr=0.98, det_window=10, det_k=3, doppler_std=0.4,
        seed=0, policies=(EPIC_MAP,), delta=0.05, reset_factor=0.5, robust_lam0=None,
        temper=0.5, max_session=None, session_log=False):
    rng = np.random.default_rng(seed)
    S, Sv, A, M = T.S, T.Sv, T.A, T.M
    logv = np.tile(np.log(T.speeds), 2)
    C = guess_confusion(Sv, p_wrong)
    hint_rows = temper * C.T / C.T.sum(1, keepdims=True) + (1 - temper) / Sv
    rows = np.arange(n_users)
    lam_start = alpha if robust_lam0 is None else robust_lam0
    for p in policies:
        if SPECS[p]["kind"] != "epic":
            raise ValueError("EPIC-A policies only")
    if session_log and not max_session:
        raise ValueError("session_log needs a max_session")

    speed = rng.integers(0, Sv, n_users)
    guess = np.array([rng.choice(Sv, p=C[g]) for g in speed])
    snr_mean, prof, p_map = maps.drop(rng, n_users)
    shadow = rng.normal(0, shadow_std, n_users)
    start = np.zeros(n_users); age = np.zeros(n_users)

    def prof_prior(sp, idx):
        k = len(idx)
        if sp["prof"] == "flat":   p = np.full(k, 0.5)
        elif sp["prof"] == "map":  p = temper * p_map[idx] + (1 - temper) * 0.5
        elif sp["prof"] == "map_raw": p = p_map[idx]
        elif sp["prof"] == "oracle": p = np.where(prof[idx] == 1, 0.999, 0.001)
        else:                      p = np.full(k, 0.001)
        return np.stack([1 - p, p], 1)

    def speed_prior(sp, idx):
        return hint_rows[guess[idx]] if sp["speed"] == "hint" else np.full((len(idx), Sv), 1 / Sv)

    pol = {p: dict(lam=np.zeros(n_users), logprior=np.zeros((n_users, S)), logpost=np.zeros((n_users, S)),
                   profp=np.zeros((n_users, 2)), nack=np.zeros((n_users, det_window)),
                   g_err=np.zeros(S), g_n=np.zeros(S), g_bits=np.zeros(S), g_dmrs=np.zeros(S),
                   su_err=np.zeros((n_users, S)), su_n=np.zeros((n_users, S)), log=[]) for p in policies}

    def close_sessions(p, idx):
        st = pol[p]
        if session_log:
            keep = idx[start[idx] <= n_slots - max_session]
            r, g = np.nonzero(st["su_n"][keep] > 0)
            st["log"].append(np.stack([keep[r], start[keep[r]], g, st["su_err"][keep[r], g],
                                       st["su_n"][keep[r], g]], 1).astype(np.int32))
        st["su_err"][idx] = 0.0; st["su_n"][idx] = 0.0

    def fresh(p, idx):
        st, sp = pol[p], SPECS[p]
        st["nack"][idx] = 0.0
        st["lam"][idx] = lam_start
        pp, sv = prof_prior(sp, idx), speed_prior(sp, idx)
        st["profp"][idx] = pp
        st["logprior"][idx] = np.log((pp[:, :, None] * sv[:, None, :]).reshape(len(idx), S) + 1e-12)
        st["logpost"][idx] = st["logprior"][idx]

    for p in policies:
        fresh(p, rows)

    for t in range(n_slots):
        new = rng.random(n_users) < 1.0 / mean_session
        if max_session:
            new |= age >= max_session
        age = np.where(new, 0, age) + 1
        if new.any():
            idx = np.where(new)[0]
            for p in policies:
                close_sessions(p, idx)
            speed[idx] = rng.integers(0, Sv, len(idx))
            guess[idx] = np.array([rng.choice(Sv, p=C[g]) for g in speed[idx]])
            snr_mean[idx], prof[idx], p_map[idx] = maps.drop(rng, len(idx))
            shadow[idx] = rng.normal(0, shadow_std, len(idx))
            start[idx] = t
            for p in policies:
                fresh(p, idx)
        ch = rng.random(n_users) < p_speed_change
        if ch.any():
            speed[ch] = np.clip(speed[ch] + rng.choice([-1, 1], ch.sum()), 0, Sv - 1)
        g_true = prof * Sv + speed

        shadow = shadow_corr * shadow + np.sqrt(1 - shadow_corr ** 2) * rng.normal(0, shadow_std, n_users)
        snr = np.clip(snr_mean + shadow, -5, 30)
        rep = snr + rng.normal(0, snr_report_std, n_users)
        qt, qr = T.idx(snr), T.idx(rep)
        rep_tab = T.rep[:, qr].transpose(1, 0, 2, 3)
        u_draw = rng.random(n_users)
        dop = logv[g_true] + rng.normal(0, doppler_std, n_users)
        slot_pos = t % det_window

        for p in policies:
            st = pol[p]
            lp = st["logpost"]
            w = np.exp(lp - lp.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
            a, m = _select(risk_of(w, rep_tab, True, delta), st["lam"], T.tbs)
            fail = (u_draw < T.true[g_true, qt, a, m]).astype(float)
            np.add.at(st["g_err"], g_true, fail)
            np.add.at(st["g_n"], g_true, 1.0)
            np.add.at(st["g_bits"], g_true, (1 - fail) * T.tbs[a, m])
            np.add.at(st["g_dmrs"], g_true, T.dmrs_sym[a])
            st["su_err"][rows, g_true] += fail; st["su_n"][rows, g_true] += 1
            st["lam"] = np.minimum(st["lam"] + eta * (alpha - fail), 1.0)
            lik = np.clip(rep_tab[rows, :, a, m], 1e-3, 1 - 1e-3)
            ll = np.where(fail[:, None] > 0, np.log(lik), np.log1p(-lik))
            has = (T.dmrs_sym[a] >= 2)[:, None]
            ll = ll + np.where(has, -0.5 * ((dop[:, None] - logv[None]) / doppler_std) ** 2, 0.0)
            st["logpost"] = forget * st["logpost"] + (1 - forget) * st["logprior"] + ll
            st["nack"][:, slot_pos] = fail
            burst = st["nack"].sum(1) >= det_k
            if burst.any():
                pp = st["profp"][burst]
                st["logpost"][burst] = np.log(np.repeat(pp, Sv, 1) / Sv + 1e-12)
                lb = st["lam"][burst]
                st["lam"][burst] = np.where(lb > 0, lb * reset_factor, lb)
                st["nack"][burst] = 0.0

    for p in policies:
        close_sessions(p, rows)
    out = []
    for p in policies:
        st = pol[p]
        for gi, name in enumerate(T.names):
            n = max(st["g_n"][gi], 1)
            out.append(dict(policy=p, group=name, bler=st["g_err"][gi] / n,
                            goodput_kbit_per_slot=st["g_bits"][gi] / n / 1e3, dmrs_symbols=st["g_dmrs"][gi] / n))
        n = st["g_n"].sum(); seen = st["g_n"] > 0
        r = dict(policy=p, group="all", bler=st["g_err"].sum() / n, goodput_kbit_per_slot=st["g_bits"].sum() / n / 1e3,
                 dmrs_symbols=st["g_dmrs"].sum() / n, worst_group_bler=(st["g_err"][seen] / st["g_n"][seen]).max())
        if session_log:
            lg = np.concatenate(st["log"]) if st["log"] else np.zeros((0, 5), np.int32)
            r["sessions"] = lg[np.lexsort((lg[:, 1], lg[:, 0]))]
        out.append(r)
    return out


def certify(grid_nlos, grid_los, map_paths, alpha, setting, cache_dir, calib_seeds=range(16), test_seeds=range(5),
            n_users=1000, n_slots=2000, N=R.MS, delta_ltt=0.05, log=print):
    """Certificate for one fixed setting (|Theta| = 1) over the 8 groups, then a test on fresh seeds.
    Calibration and test both cap sessions at N slots."""
    T = Joint(grid_nlos, grid_los)
    maps = load_maps(map_paths)
    tag = ckpt.key(grids=[os.path.basename(grid_nlos), os.path.basename(grid_los)],
                   maps=[os.path.basename(p) for p in map_paths])

    def one(seed, slog):
        args = dict(alpha=alpha, n_users=n_users, n_slots=n_slots, seed=seed, max_session=N, session_log=slog, **setting)
        path = os.path.join(cache_dir, "map_%s_%s.pkl" % (tag, ckpt.key(**args)))
        return ckpt.cached(path, lambda: pd.DataFrame(run(T, maps, **args)))

    cal = []
    for s in calib_seeds:
        cal.append(one(1000 + s, True)); log(f"calibration seed {s} done")
    fr = [f[f.group == "all"].iloc[0] for f in cal]
    b = R.session_bound([f["sessions"] for f in fr], alpha, N, delta_ltt / T.S, T.names, n_users,
                        len(calib_seeds), n_slots)
    test = []
    for s in test_seeds:
        d = one(s, False).copy(); d["seed"] = s; test.append(d)
    return b, R.summarize(test), all(b.ucb_y <= 0)

"""EPIC-A review round 3: our SALAD against the authors' released SALAD (github.com/NVlabs/salad).

run() replays exactly the traffic of epic_rev.run (same random stream: groups, sessions,
shadowing, SNR reports and outcome draws) and runs, on that same traffic, with the DM-RS
chosen by the speed rule as in the paper's "SALAD + speed-rule DM-RS":
  "SALAD (ours)"             our vectorized reimplementation, bit-exact with epic_rev.run
  "SALAD (NVlabs, defaults)" the authors' SALAD class with its released default settings
  "SALAD (NVlabs, our settings)" the authors' class with the settings our reimplementation uses
The authors' SALAD infers the SINR from ACK/NACK alone; each session gets a fresh object whose
SINR estimate starts at that session's first SNR report. Ours adds a learned offset to every
SNR report. Both use the same logistic BLER model fitted to our tables (epic_a3c.logistic_fit).
"""
import os, sys
import numpy as np
import pandas as pd
import ckpt
import epic_a3c as E
import epic_rev as R
from epic_a2 import guess_confusion

OURS, NV_DEF, NV_OURS = "SALAD (ours)", "SALAD (NVlabs, defaults)", "SALAD (NVlabs, our settings)"


def _nv_import(repo):
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from algos import SALAD
    from utils import StudentSINREstimator
    return SALAD, StudentSINREstimator


def run(T, alpha=0.10, n_users=1000, n_slots=2000, p_wrong=0.2, mean_session=100,
        p_speed_change=1 / 200, snr_report_std=1.0, snr_mean_range=(3, 25), shadow_std=2.0,
        shadow_corr=0.98, doppler_std=0.4, seed=0, max_session=R.MS, salad=None,
        nv_repo="/content/salad", policies=(OURS, NV_DEF, NV_OURS)):
    SAL = dict(E.SALAD, **(salad or {}))
    rng = np.random.default_rng(seed)
    rng_bl = np.random.default_rng(seed + 555)
    np.random.seed(seed + 777)                      # the authors' code draws from np.random
    S, A, M = T.S, T.A, T.M
    speeds = np.array(T.cfg["speeds_kmh"], float)
    logv = np.log(speeds)
    C = guess_confusion(S, p_wrong)
    rule = np.minimum(np.arange(S), A - 1)
    rows = np.arange(n_users)
    sal_c, sal_s = E.logistic_fit(T)
    nv = [p for p in policies if p != OURS]
    if nv:
        NVSALAD, Student = _nv_import(nv_repo)
        k_e = SAL["k_E"] * alpha / 0.1
        nv_args = {NV_DEF: dict(),
                   NV_OURS: dict(rho_calibration=SAL["rho"], prob_probe=SAL["p_probe"], k_e=k_e,
                                 score_window=SAL["T"], bler_target_probe=min(SAL["tau_probe"], 0.99))}
        nv_lr = {NV_DEF: 1.0, NV_OURS: SAL["eps"]}

    true_g = rng.integers(0, S, n_users)
    guess = np.array([rng.choice(S, p=C[g]) for g in true_g])
    snr_mean = rng.uniform(*snr_mean_range, n_users)
    shadow = rng.normal(0, shadow_std, n_users)

    def acc():
        return dict(g_err=np.zeros(S), g_n=np.zeros(S), g_bits=np.zeros(S), g_dmrs=np.zeros(S))
    st = {p: acc() for p in policies}
    o = dict(sd=np.zeros(n_users), sE=np.zeros(n_users), hb=np.zeros((n_users, SAL["T"])),
             hn=np.zeros((n_users, SAL["T"])), hc=np.zeros(n_users))
    objs = {p: [None] * n_users for p in nv}
    last = {p: [None] * n_users for p in nv}       # NACK of the previous slot, fed back before the next decision

    def fresh(idx, rep):
        o["sd"][idx] = 0.0; o["sE"][idx] = 0.0; o["hb"][idx] = 0.0; o["hn"][idx] = 0.0; o["hc"][idx] = 0
        for p in nv:
            for u in idx:
                a = rule[guess[u]]
                prm = dict(center=sal_c[a].copy(), scale=sal_s[a].copy())
                est = Student(prm, sinr_init=float(rep[u]), learning_rate_init=nv_lr[p])
                objs[p][u] = NVSALAD(alpha, prm, est, **nv_args[p]); last[p][u] = None

    age = np.zeros(n_users)
    for t in range(n_slots):
        new = rng.random(n_users) < 1.0 / mean_session
        if max_session:
            new |= age >= max_session
        age = np.where(new, 0, age) + 1
        if new.any():
            k = int(new.sum())
            true_g[new] = rng.integers(0, S, k)
            guess[new] = np.array([rng.choice(S, p=C[g]) for g in true_g[new]])
            snr_mean[new] = rng.uniform(*snr_mean_range, k)
            shadow[new] = rng.normal(0, shadow_std, k)
        pending = rows if t == 0 else np.where(new)[0]      # sessions that start in this slot
        ch = rng.random(n_users) < p_speed_change
        if ch.any():
            true_g[ch] = np.clip(true_g[ch] + rng.choice([-1, 1], ch.sum()), 0, S - 1)
        shadow = shadow_corr * shadow + np.sqrt(1 - shadow_corr ** 2) * rng.normal(0, shadow_std, n_users)
        snr = np.clip(snr_mean + shadow, -5, 30)
        rep = snr + rng.normal(0, snr_report_std, n_users)
        qt = T.idx(snr)
        u_draw = rng.random(n_users)
        rng.normal(0, doppler_std, n_users)              # the Doppler draw of epic_rev.run, unused here
        if len(pending):
            fresh(pending, rep)
        a = rule[guess]

        for p in policies:
            if p == OURS:
                k_E = SAL["k_E"] * alpha / 0.1
                tau = np.clip(alpha + k_E * o["sE"], 1e-4, 1.0)
                nh = np.maximum(o["hc"], 1)
                score = (o["hb"] - o["hn"]).sum(1) / nh
                var = (o["hb"] * (1 - o["hb"])).sum(1) / nh ** 2
                under = (o["hc"] >= SAL["T"]) & (score / np.sqrt(np.maximum(var, 1e-9)) > SAL["rho"])
                probe = under & (rng_bl.random(n_users) < SAL["p_probe"])
                tau = np.where(probe, SAL["tau_probe"], tau)
                bl = 1 - 1 / (1 + np.exp(-((rep + o["sd"])[:, None] - sal_c[a]) / sal_s[a]))
                okm = bl <= tau[:, None]
                m = np.where(okm.any(1), M - 1 - okm[:, ::-1].argmax(1), 0)
                b_used = np.clip(bl[rows, m], 0.01, 0.99)
            else:
                m = np.array([objs[p][u](last[p][u]) for u in range(n_users)])
            fail = (u_draw < T.true[true_g, qt, a, m]).astype(float)
            s_ = st[p]
            np.add.at(s_["g_err"], true_g, fail); np.add.at(s_["g_n"], true_g, 1.0)
            np.add.at(s_["g_bits"], true_g, (1 - fail) * T.tbs[a, m]); np.add.at(s_["g_dmrs"], true_g, T.dmrs_sym[a])
            if p == OURS:
                o["sd"] += SAL["eps"] / np.clip(sal_s[a, m], 0.5, 10) * (b_used - fail)
                o["sE"] += alpha - fail
                o["hb"] = np.roll(o["hb"], 1, 1); o["hn"] = np.roll(o["hn"], 1, 1)
                o["hb"][:, 0] = b_used; o["hn"][:, 0] = fail
                o["hc"] = np.minimum(o["hc"] + 1, SAL["T"])
            else:
                for u in range(n_users):
                    last[p][u] = int(fail[u])

    out = []
    for p in policies:
        s_ = st[p]
        for gi, v in enumerate(speeds):
            n = max(s_["g_n"][gi], 1)
            out.append(dict(policy=p, group=f"{int(v)}kmh", bler=s_["g_err"][gi] / n,
                            goodput_kbit_per_slot=s_["g_bits"][gi] / n / 1e3, dmrs_symbols=s_["g_dmrs"][gi] / n,
                            n=s_["g_n"][gi], err=s_["g_err"][gi]))
        n = s_["g_n"].sum()
        out.append(dict(policy=p, group="all", bler=s_["g_err"].sum() / n,
                        goodput_kbit_per_slot=s_["g_bits"].sum() / n / 1e3, dmrs_symbols=s_["g_dmrs"].sum() / n,
                        n=n, err=s_["g_err"].sum()))
    return out


def _job(job):
    path, grid_path, args = job
    return ckpt.cached(path, lambda: pd.DataFrame(run(R.tables(grid_path), **args)))


def runs(grid_path, arg_list, cache_dir, tag="nv", workers=None):
    """One cached simulation per entry of arg_list, on all CPU cores; returns their DataFrames."""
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

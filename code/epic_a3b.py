"""EPIC-A stage 3b: map prior from real-city maps, plus SALAD and joint Thompson sampling."""
import json
import numpy as np
import pandas as pd
from epic_a2 import Tables, guess_confusion, _select
from epic_a3c import risk_of, SALAD, logistic_fit

SPECS = {
    "OLLA-dmrs3":                 dict(kind="olla", dmrs=3),
    "OLLA-speed-rule":            dict(kind="olla", dmrs="rule"),
    "EPIC (NLoS tables only)":    dict(kind="epic", speed="hint", prof="nlos"),
    "EPIC (flat)":                dict(kind="epic", speed="flat", prof="flat"),
    "EPIC (speed hint)":          dict(kind="epic", speed="hint", prof="flat"),
    "EPIC (speed hint + RT map)": dict(kind="epic", speed="hint", prof="map"),
    "EPIC (speed hint + RT map, untempered)": dict(kind="epic", speed="hint", prof="map_raw"),
    "EPIC (oracle profile)":      dict(kind="epic", speed="hint", prof="oracle"),
}
POLICIES = list(SPECS)
PROF = ["NLoS", "LoS"]
SPECS.update({
    "SALAD-dmrs3":              dict(kind="salad", dmrs=3),
    "SALAD + speed-rule DM-RS": dict(kind="salad", dmrs="rule"),
    "Joint Thompson sampling":  dict(kind="ts", speed="hint", prof="map"),
})
BASELINES_2025 = ["SALAD-dmrs3", "SALAD + speed-rule DM-RS", "Joint Thompson sampling"]


class Joint:
    """8 groups = {NLoS (TDL-C 300 ns), LoS (TDL-D 30 ns)} x speeds."""

    def __init__(self, grid_nlos, grid_los, snr_report_std=1.0):
        tn, tl = Tables(grid_nlos, snr_report_std), Tables(grid_los, snr_report_std)
        assert tn.cfg["mcs"] == tl.cfg["mcs"] and tn.cfg["speeds_kmh"] == tl.cfg["speeds_kmh"]
        self.speeds = np.array(tn.cfg["speeds_kmh"], float)
        self.Sv = len(self.speeds); self.S = 2 * self.Sv
        self.A, self.M = tn.A, tn.M
        self.true = np.concatenate([tn.true, tl.true], 0)
        self.rep = np.concatenate([tn.rep, tl.rep], 0)
        self.tbs, self.dmrs_sym, self.snr, self.idx = tn.tbs, tn.dmrs_sym, tn.snr, tn.idx
        self.names = [f"{p}-{int(v)}kmh" for p in PROF for v in self.speeds]


def _blur(a, sigma):
    if sigma <= 0:
        return a
    k = np.arange(-int(3 * sigma) - 1, int(3 * sigma) + 2)
    w = np.exp(-0.5 * (k / sigma) ** 2); w /= w.sum()
    a = np.apply_along_axis(lambda r: np.convolve(r, w, "same"), 0, a)
    return np.apply_along_axis(lambda r: np.convolve(r, w, "same"), 1, a)


class Maps:
    """Usable cells of every scene, with mean SNR, LoS flag and the map's LoS prior."""

    def __init__(self, paths, loc_err_m=5.0, min_snr_db=0.0):
        self.scene, self.snr, self.los, self.cell_xy, self.p_los_map = [], [], [], [], []
        self.loc_err = loc_err_m
        self.grids = []
        for si, p in enumerate(paths):
            d = np.load(p)
            u, los, cell = d["usable"] & (d["snr_db"] >= min_snr_db), d["los"], float(d["cell"])
            num = _blur((u & los).astype(float), loc_err_m / cell)
            den = _blur(u.astype(float), loc_err_m / cell)
            pmap = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.5)
            iy, ix = np.where(u)
            self.scene += [si] * len(iy)
            self.snr += list(np.clip(d["snr_db"][iy, ix], -5, 30))
            self.los += list(los[iy, ix])
            self.cell_xy += list(zip(iy, ix))
            self.grids.append(dict(pmap=pmap, cell=cell, shape=u.shape))
        self.scene, self.snr = np.array(self.scene), np.array(self.snr)
        self.los = np.array(self.los, bool); self.cell_xy = np.array(self.cell_xy)
        self.n = len(self.snr)

    def map_prior_true_pos(self):
        return np.array([self.grids[s]["pmap"][tuple(c)] for s, c in zip(self.scene, self.cell_xy)])

    def drop(self, rng, k):
        c = rng.integers(0, self.n, k)
        p = np.empty(k)
        for j, ci in enumerate(c):
            g = self.grids[self.scene[ci]]
            iy, ix = self.cell_xy[ci] + np.rint(rng.normal(0, self.loc_err / g["cell"], 2)).astype(int)
            iy = np.clip(iy, 0, g["shape"][0] - 1); ix = np.clip(ix, 0, g["shape"][1] - 1)
            p[j] = g["pmap"][iy, ix]
        return self.snr[c], self.los[c].astype(int), np.clip(p, 0.02, 0.98)


class PointMaps:
    """Same interface as Maps, for datasets given as user points (DeepMIMO)."""

    def __init__(self, paths, loc_err_m=5.0, min_snr_db=0.0):
        from scipy.spatial import cKDTree
        self.loc_err = loc_err_m
        self.trees, self.lospt, self.scene, self.snr, self.los, self.xy = [], [], [], [], [], []
        for si, p in enumerate(paths):
            d = np.load(p)
            u = d["usable"] & (d["snr_db"] >= min_snr_db)
            xy, los = d["xy"][u], d["los"][u].astype(bool)
            self.trees.append(cKDTree(xy)); self.lospt.append(los)
            self.scene += [si] * len(xy); self.snr += list(np.clip(d["snr_db"][u], -5, 30))
            self.los += list(los); self.xy += list(xy)
        self.scene, self.snr = np.array(self.scene), np.array(self.snr)
        self.los, self.xy = np.array(self.los, bool), np.array(self.xy)
        self.n = len(self.snr)

    def p_los_at(self, si, xy):
        s = max(self.loc_err, 1.0)
        dist, idx = self.trees[si].query(xy, k=64, distance_upper_bound=3 * s)
        ok = np.isfinite(dist)
        w = np.where(ok, np.exp(-0.5 * (np.where(ok, dist, 0) / s) ** 2), 0.0)
        lp = np.where(ok, self.lospt[si][np.minimum(idx, len(self.lospt[si]) - 1)], 0)
        tot = w.sum(-1)
        return np.where(tot > 0, (w * lp).sum(-1) / np.maximum(tot, 1e-12), 0.5)

    def map_prior_true_pos(self):
        out = np.empty(self.n)
        for si in np.unique(self.scene):
            m = self.scene == si
            out[m] = self.p_los_at(si, self.xy[m])
        return out

    def drop(self, rng, k):
        c = rng.integers(0, self.n, k)
        rep = self.xy[c] + rng.normal(0, self.loc_err, (k, 2))
        p = np.empty(k)
        for si in np.unique(self.scene[c]):
            m = self.scene[c] == si
            p[m] = self.p_los_at(si, rep[m])
        return self.snr[c], self.los[c].astype(int), np.clip(p, 0.02, 0.98)


def load_maps(paths, loc_err_m=5.0, min_snr_db=0.0):
    pts = ["xy" in np.load(p).files for p in paths]
    if all(pts):
        return PointMaps(paths, loc_err_m, min_snr_db)
    if any(pts):
        raise ValueError("Mix of grid maps and point maps: use one kind per run")
    return Maps(paths, loc_err_m, min_snr_db)


def run(T, maps, alpha=0.10, n_users=1000, n_slots=2000, p_wrong=0.2, mean_session=100,
        p_speed_change=1 / 200, forget=0.98, snr_report_std=1.0, eta=0.02,
        shadow_std=2.0, shadow_corr=0.98, det_window=10, det_k=3, doppler_std=0.4,
        seed=0, policies=POLICIES, delta=0.05, reset_factor=0.5, robust_lam0=None,
        temper=0.5, lam_floor=None, salad=None):
    SAL = dict(SALAD, **(salad or {}))
    rng = np.random.default_rng(seed)
    S, Sv, A, M = T.S, T.Sv, T.A, T.M
    logv = np.tile(np.log(T.speeds), 2)
    C = guess_confusion(Sv, p_wrong)
    hint_rows = temper * C.T / C.T.sum(1, keepdims=True) + (1 - temper) / Sv
    thr = np.full((A, M), np.inf)
    for a in range(A):
        for m in range(M):
            okq = np.where(T.true[0, :, a, m] <= alpha)[0]
            if len(okq):
                thr[a, m] = T.snr[okq[0]]
    rule = np.minimum(np.arange(Sv), A - 1)
    step_down = 0.5; step_up = step_down * alpha / (1 - alpha)
    rows = np.arange(n_users)
    lam_start = alpha if robust_lam0 is None else robust_lam0

    speed = rng.integers(0, Sv, n_users)
    guess = np.array([rng.choice(Sv, p=C[g]) for g in speed])
    snr_mean, prof, p_map = maps.drop(rng, n_users)
    shadow = rng.normal(0, shadow_std, n_users)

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

    pol = {p: dict(off=np.zeros(n_users), lam=np.zeros(n_users),
                   logprior=np.zeros((n_users, S)), logpost=np.zeros((n_users, S)),
                   profp=np.zeros((n_users, 2)), nack=np.zeros((n_users, det_window)),
                   sess_err=np.zeros(n_users), sess_len=np.zeros(n_users),
                   g_err=np.zeros(S), g_n=np.zeros(S), g_bits=np.zeros(S), g_dmrs=np.zeros(S),
                   sess_total=0, sess_bad=0,
                   sd=np.zeros(n_users), sE=np.zeros(n_users), hb=np.zeros((n_users, SAL["T"])),
                   hn=np.zeros((n_users, SAL["T"])), hc=np.zeros(n_users)) for p in policies}
    if any(SPECS[p]["kind"] == "salad" for p in policies):
        sal_c, sal_s = logistic_fit(T)
    rng_bl = np.random.default_rng(seed + 555)

    def fresh(p, idx):
        st, sp = pol[p], SPECS[p]
        for key in ("off", "sess_err", "sess_len"):
            st[key][idx] = 0.0
        st["nack"][idx] = 0.0
        if sp["kind"] == "salad":
            st["sd"][idx] = 0.0; st["sE"][idx] = 0.0; st["hb"][idx] = 0.0; st["hn"][idx] = 0.0; st["hc"][idx] = 0
        if sp["kind"] in ("epic", "ts"):
            st["lam"][idx] = lam_start
            pp, sv = prof_prior(sp, idx), speed_prior(sp, idx)
            st["profp"][idx] = pp
            st["logprior"][idx] = np.log((pp[:, :, None] * sv[:, None, :]).reshape(len(idx), S) + 1e-12)
            st["logpost"][idx] = st["logprior"][idx]

    for p in policies:
        fresh(p, rows)

    for t in range(n_slots):
        new = rng.random(n_users) < 1.0 / mean_session
        if new.any():
            idx = np.where(new)[0]
            for p in policies:
                st = pol[p]
                done = new & (st["sess_len"] >= 30)
                st["sess_total"] += int(done.sum())
                st["sess_bad"] += int((st["sess_err"][done] / st["sess_len"][done] > 2 * alpha).sum())
            speed[idx] = rng.integers(0, Sv, len(idx))
            guess[idx] = np.array([rng.choice(Sv, p=C[g]) for g in speed[idx]])
            snr_mean[idx], prof[idx], p_map[idx] = maps.drop(rng, len(idx))
            shadow[idx] = rng.normal(0, shadow_std, len(idx))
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
                bl = 1 - 1 / (1 + np.exp(-((rep + st["sd"])[:, None] - sal_c[a]) / sal_s[a]))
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
                w = np.exp(lp - lp.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
                a, m = _select(risk_of(w, rep_tab, True, delta), st["lam"], T.tbs)
            fail = (u_draw < T.true[g_true, qt, a, m]).astype(float)
            np.add.at(st["g_err"], g_true, fail)
            np.add.at(st["g_n"], g_true, 1.0)
            np.add.at(st["g_bits"], g_true, (1 - fail) * T.tbs[a, m])
            np.add.at(st["g_dmrs"], g_true, T.dmrs_sym[a])
            st["sess_err"] += fail; st["sess_len"] += 1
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
            st["lam"] = np.minimum(st["lam"] + eta * (alpha - fail), 1.0)
            if lam_floor is not None:
                st["lam"] = np.maximum(st["lam"], lam_floor)
            lik = np.clip(rep_tab[rows, :, a, m], 1e-3, 1 - 1e-3)
            ll = np.where(fail[:, None] > 0, np.log(lik), np.log1p(-lik))
            has = (T.dmrs_sym[a] >= 2)[:, None]
            ll = ll + np.where(has, -0.5 * ((dop[:, None] - logv[None]) / doppler_std) ** 2, 0.0)
            st["logpost"] = forget * st["logpost"] + (1 - forget) * st["logprior"] + ll
            if sp["kind"] == "ts":
                continue
            st["nack"][:, slot_pos] = fail
            burst = st["nack"].sum(1) >= det_k
            if burst.any():
                pp = st["profp"][burst]
                st["logpost"][burst] = np.log(np.repeat(pp, Sv, 1) / Sv + 1e-12)
                lb = st["lam"][burst]
                st["lam"][burst] = np.where(lb > 0, lb * reset_factor, lb)
                st["nack"][burst] = 0.0

    out = []
    for p in policies:
        st = pol[p]
        for gi, name in enumerate(T.names):
            n = max(st["g_n"][gi], 1)
            out.append(dict(policy=p, group=name, bler=st["g_err"][gi] / n,
                            goodput_kbit_per_slot=st["g_bits"][gi] / n / 1e3,
                            dmrs_symbols=st["g_dmrs"][gi] / n))
        for pi, pn in enumerate(PROF):
            sl = slice(pi * Sv, (pi + 1) * Sv); n = max(st["g_n"][sl].sum(), 1)
            out.append(dict(policy=p, group=pn, bler=st["g_err"][sl].sum() / n,
                            goodput_kbit_per_slot=st["g_bits"][sl].sum() / n / 1e3,
                            dmrs_symbols=st["g_dmrs"][sl].sum() / n))
        n = st["g_n"].sum(); seen = st["g_n"] > 0
        out.append(dict(policy=p, group="all", bler=st["g_err"].sum() / n,
                        goodput_kbit_per_slot=st["g_bits"].sum() / n / 1e3,
                        dmrs_symbols=st["g_dmrs"].sum() / n,
                        sessions_over_2x_target=st["sess_bad"] / max(st["sess_total"], 1),
                        worst_group_bler=(st["g_err"][seen] / st["g_n"][seen]).max()))
    return out


def run_seeds(grid_nlos, grid_los, map_paths, seeds=range(5), loc_err_m=5.0, min_snr_db=0.0,
              snr_report_std=1.0, log=print, cache_dir=None, **kw):
    """cache_dir: one .pkl per seed is saved there and reused on the next run."""
    import os, ckpt
    T = Joint(grid_nlos, grid_los, snr_report_std)
    maps = load_maps(map_paths, loc_err_m, min_snr_db)
    pm = maps.map_prior_true_pos()
    log(f"{maps.n} usable user positions; LoS share {maps.los.mean():.2f}; map P(LoS) averages "
        f"{pm[maps.los].mean():.2f} on LoS cells and {pm[~maps.los].mean():.2f} on NLoS cells")
    frames = []
    for s in seeds:
        path = cache_dir and os.path.join(cache_dir, "seed%d_%s.pkl" % (s, ckpt.key(
            grids=[os.path.basename(grid_nlos), os.path.basename(grid_los)],
            maps=[os.path.basename(p) for p in map_paths], loc_err_m=loc_err_m, min_snr_db=min_snr_db,
            snr_report_std=snr_report_std, seed=s, **kw)))
        df = ckpt.cached(path, lambda: pd.DataFrame(run(T, maps, seed=s, snr_report_std=snr_report_std, **kw)))
        df["seed"] = s
        frames.append(df); log(f"seed {s} done")
    d = pd.concat(frames)
    num = [c for c in ["bler", "goodput_kbit_per_slot", "dmrs_symbols",
                       "sessions_over_2x_target", "worst_group_bler"] if c in d]
    g = d.groupby(["policy", "group"])[num]
    return d, g.mean(), 1.96 * g.std(ddof=1) / np.sqrt(g.count())

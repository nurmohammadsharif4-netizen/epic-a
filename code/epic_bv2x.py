"""EPIC-A stage 3d: replay measured Berlin V2X drives, plus SALAD and joint Thompson sampling."""
import numpy as np
import pandas as pd
from epic_a2 import Tables, _select
from epic_a3c import risk_of, SALAD, logistic_fit

SPEED_BINS = [(0, 15, "0-15kmh"), (15, 45, "15-45kmh"), (45, 1e9, "45+kmh")]
SPECS = {
    "OLLA-dmrs3":            dict(kind="olla", dmrs=3),
    "OLLA-speed-rule":       dict(kind="olla", dmrs="rule"),
    "EPIC (flat)":           dict(kind="epic", prior="flat"),
    "EPIC (area hint)":      dict(kind="epic", prior="area"),
    "EPIC (oracle speed group)": dict(kind="epic", prior="oracle"),
}
POLICIES = list(SPECS)
SPECS.update({
    "SALAD-dmrs3":              dict(kind="salad", dmrs=3),
    "SALAD + speed-rule DM-RS": dict(kind="salad", dmrs="rule"),
    "Joint Thompson sampling":  dict(kind="ts", prior="area"),
})
BASELINES_2025 = ["SALAD-dmrs3", "SALAD + speed-rule DM-RS", "Joint Thompson sampling"]


def load_traces(path, max_gap_s=2.0, min_len=60):
    cols = ["device", "measurement", "area", "speed_kmh", "PCell_SNR_1"]
    d = pd.read_parquet(path, columns=cols).dropna(subset=["speed_kmh", "PCell_SNR_1"]).sort_index()
    d["area"] = d["area"].fillna("UNKNOWN").astype(str)
    out = []
    for (dev, m), g in d.groupby(["device", "measurement"]):
        gap = g.index.to_series().diff().dt.total_seconds().fillna(1.0).values > max_gap_s
        for _, h in g.groupby(np.cumsum(gap)):
            if len(h) >= min_len:
                out.append(dict(device=dev, measurement=int(m), snr=h["PCell_SNR_1"].to_numpy(float),
                                speed=h["speed_kmh"].to_numpy(float), area=h["area"].to_numpy(str)))
    return out


def group_of_speed(v, speeds):
    """Nearest grid speed group in log-speed."""
    lv = np.log(np.maximum(v, 3.0))
    return np.abs(lv[..., None] - np.log(speeds)[None]).argmin(-1)


def area_prior(traces, speeds, smooth=1.0):
    areas = sorted({a for t in traces for a in t["area"]})
    S = len(speeds); P = {}
    for a in areas:
        g = np.concatenate([group_of_speed(t["speed"][t["area"] == a], speeds) for t in traces])
        c = np.bincount(g, minlength=S) + smooth
        P[a] = c / c.sum()
    return P


def _interp_true(T, speeds, v, qt, a, m):
    """BLER at measured speed v: linear in speed between neighbouring grid speeds."""
    v = np.clip(v, speeds[0], speeds[-1])
    i = np.clip(np.searchsorted(speeds, v) - 1, 0, len(speeds) - 2)
    w = (v - speeds[i]) / (speeds[i + 1] - speeds[i])
    return (1 - w) * T.true[i, qt, a, m] + w * T.true[i + 1, qt, a, m]


def run(T, traces, prior_by_area, alpha=0.10, n_users=1000, n_slots=2000, mean_session=100,
        slots_per_sample=50, forget=0.98, snr_report_std=1.0, eta=0.02, det_window=10, det_k=3,
        doppler_std=0.4, seed=0, policies=POLICIES, delta=0.05, reset_factor=0.5,
        robust_lam0=None, temper=0.5, lam_floor=None, salad=None):
    SAL = dict(SALAD, **(salad or {}))
    rng = np.random.default_rng(seed)
    S, A, M = T.S, T.A, T.M
    speeds = np.array(T.cfg["speeds_kmh"], float); logv = np.log(speeds)
    thr = np.full((A, M), np.inf)
    for a in range(A):
        for m in range(M):
            okq = np.where(T.true[0, :, a, m] <= alpha)[0]
            if len(okq):
                thr[a, m] = T.snr[okq[0]]
    rule = np.minimum(np.arange(S), A - 1)
    step_down = 0.5; step_up = step_down * alpha / (1 - alpha)
    rows = np.arange(n_users)
    lam_start = alpha if robust_lam0 is None else robust_lam0
    lens = np.array([len(t["snr"]) for t in traces]); pick_p = lens / lens.sum()
    B = len(SPEED_BINS); areas = sorted(prior_by_area)
    tr = np.zeros(n_users, int); pos = np.zeros(n_users)

    def start(idx):
        tr[idx] = rng.choice(len(traces), len(idx), p=pick_p)
        pos[idx] = rng.uniform(0, lens[tr[idx]] - 2)

    def sample(idx):
        """Measured SNR, speed and area at each user's current trace position."""
        snr = np.empty(len(idx)); v = np.empty(len(idx)); ar = np.empty(len(idx), object)
        for j, u in enumerate(idx):
            t = traces[tr[u]]; k = int(pos[u]); f = pos[u] - k
            snr[j] = (1 - f) * t["snr"][k] + f * t["snr"][k + 1]
            v[j] = (1 - f) * t["speed"][k] + f * t["speed"][k + 1]
            ar[j] = t["area"][k]
        return snr, v, ar

    def prior_rows(p, area, v):
        kind = SPECS[p]["prior"]
        if kind == "flat":
            return np.full((len(area), S), 1 / S)
        if kind == "oracle":
            return np.eye(S)[group_of_speed(v, speeds)] * 0.999 + 0.001 / S
        P = np.array([prior_by_area.get(a, np.full(S, 1 / S)) for a in area])
        return temper * P + (1 - temper) / S

    pol = {p: dict(off=np.zeros(n_users), lam=np.zeros(n_users), logprior=np.zeros((n_users, S)),
                   logpost=np.zeros((n_users, S)), nack=np.zeros((n_users, det_window)),
                   b_err=np.zeros(B), b_n=np.zeros(B), b_bits=np.zeros(B), b_dmrs=np.zeros(B),
                   a_err=dict.fromkeys(areas, 0.0), a_n=dict.fromkeys(areas, 0.0),
                   sd=np.zeros(n_users), sE=np.zeros(n_users), hb=np.zeros((n_users, SAL["T"])),
                   hn=np.zeros((n_users, SAL["T"])), hc=np.zeros(n_users))
           for p in policies}
    if any(SPECS[p]["kind"] == "salad" for p in policies):
        sal_c, sal_s = logistic_fit(T)
    rng_bl = np.random.default_rng(seed + 555)

    def fresh(idx, area, v):
        for p in policies:
            st = pol[p]
            st["off"][idx] = 0.0; st["nack"][idx] = 0.0
            if SPECS[p]["kind"] == "salad":
                st["sd"][idx] = 0.0; st["sE"][idx] = 0.0; st["hb"][idx] = 0.0; st["hn"][idx] = 0.0; st["hc"][idx] = 0
            if SPECS[p]["kind"] in ("epic", "ts"):
                st["lam"][idx] = lam_start
                st["logprior"][idx] = np.log(prior_rows(p, area, v) + 1e-12)
                st["logpost"][idx] = st["logprior"][idx]

    out_n = 0; all_n = 0
    start(rows)
    _, v0, a0 = sample(rows)
    fresh(rows, a0, v0)
    for t in range(n_slots):
        new = rng.random(n_users) < 1.0 / mean_session
        end = pos + 1.0 / slots_per_sample >= lens[tr] - 1
        new |= end
        if new.any():
            idx = np.where(new)[0]; start(idx)
            _, vn, an = sample(idx); fresh(idx, an, vn)
        pos += 1.0 / slots_per_sample
        snr, v, area = sample(rows)
        snr = np.clip(snr, -5, 30)
        rep = snr + rng.normal(0, snr_report_std, n_users)
        qt, qr = T.idx(snr), T.idx(rep)
        rep_tab = T.rep[:, qr].transpose(1, 0, 2, 3)
        u_draw = rng.random(n_users)
        dop = np.log(np.maximum(v, 3.0)) + rng.normal(0, doppler_std, n_users)
        b = np.digitize(v, [lo for lo, _, _ in SPEED_BINS[1:]])
        vi = np.clip(v, speeds[0], speeds[-1]); i0 = np.clip(np.searchsorted(speeds, vi) - 1, 0, S - 2)
        w0 = ((vi - speeds[i0]) / (speeds[i0 + 1] - speeds[i0]))[:, None, None]
        best = ((1 - w0) * T.true[i0, qt] + w0 * T.true[i0 + 1, qt]).min((1, 2))
        feas = best <= alpha
        out_n += (~feas).sum(); all_n += n_users
        slot_pos = t % det_window
        for p in policies:
            st, sp = pol[p], SPECS[p]
            if sp["kind"] in ("olla", "salad"):
                if sp["dmrs"] == "rule":
                    hint = np.array([np.argmax(prior_by_area.get(x, np.full(S, 1 / S))) for x in area])
                    a = rule[hint]
                else:
                    a = np.full(n_users, min(sp["dmrs"], A - 1))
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
                bl = 1 - 1 / (1 + np.exp(-((rep + st["sd"])[:, None] - sal_c[a]) / sal_s[a]))
                okm = bl <= tau[:, None]
                m = np.where(okm.any(1), M - 1 - okm[:, ::-1].argmax(1), 0)
                b_used = np.clip(bl[rows, m], 0.01, 0.99)
            elif sp["kind"] == "ts":
                lp = st["logpost"]; w = np.exp(lp - lp.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
                gs = np.minimum((rng_bl.random(n_users)[:, None] > np.cumsum(w, 1)).sum(1), S - 1)
                a, m = _select(rep_tab[rows, gs], np.full(n_users, alpha), T.tbs)
            else:
                lp = st["logpost"]; w = np.exp(lp - lp.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
                a, m = _select(risk_of(w, rep_tab, True, delta), st["lam"], T.tbs)
            fail = (u_draw < _interp_true(T, speeds, v, qt, a, m)).astype(float)
            fe = feas.astype(float)
            np.add.at(st["b_err"], b, fail * fe); np.add.at(st["b_n"], b, fe)
            np.add.at(st["b_bits"], b, fe * (1 - fail) * T.tbs[a, m]); np.add.at(st["b_dmrs"], b, fe * T.dmrs_sym[a])
            for x in areas:
                mk = (area == x) & feas
                st["a_err"][x] += fail[mk].sum(); st["a_n"][x] += mk.sum()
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
                st["logpost"][burst] = np.log(1.0 / S)
                lb = st["lam"][burst]
                st["lam"][burst] = np.where(lb > 0, lb * reset_factor, lb)
                st["nack"][burst] = 0.0
    out = []
    for p in policies:
        st = pol[p]
        for bi, (_, _, name) in enumerate(SPEED_BINS):
            n = max(st["b_n"][bi], 1)
            out.append(dict(policy=p, group=name, bler=st["b_err"][bi] / n,
                            goodput_kbit_per_slot=st["b_bits"][bi] / n / 1e3, dmrs_symbols=st["b_dmrs"][bi] / n))
        for x in areas:
            out.append(dict(policy=p, group=x, bler=st["a_err"][x] / max(st["a_n"][x], 1)))
        n = st["b_n"].sum(); seen = st["b_n"] > 0
        big = [x for x in areas if st["a_n"][x] >= 0.02 * n]
        out.append(dict(policy=p, group="all", bler=st["b_err"].sum() / n,
                        goodput_kbit_per_slot=st["b_bits"].sum() / n / 1e3, dmrs_symbols=st["b_dmrs"].sum() / n,
                        worst_speed_bin_bler=(st["b_err"][seen] / st["b_n"][seen]).max(),
                        worst_area_bler=max(st["a_err"][x] / st["a_n"][x] for x in big),
                        outage_share=out_n / max(all_n, 1)))
    return out


def run_seeds(grid_path, parquet_path, seeds=range(5), snr_report_std=1.0, log=print, cache_dir=None, **kw):
    """cache_dir: one .pkl per seed, plus the fitted area prior, saved there and reused."""
    import os, ckpt
    T = Tables(grid_path, snr_report_std)
    speeds = np.array(T.cfg["speeds_kmh"], float)
    traces = load_traces(parquet_path)
    cal = [t for t in traces if t["measurement"] % 2 == 0]
    test = [t for t in traces if t["measurement"] % 2 == 1]
    prior = ckpt.cached(cache_dir and os.path.join(cache_dir, "area_prior.pkl"), lambda: area_prior(cal, speeds))
    log(f"{len(traces)} drive segments ({sum(len(t['snr']) for t in traces) / 3600:.1f} h); "
        f"calibration {len(cal)}, test {len(test)}")
    log("P(speed group | area), from the calibration drives:\n" +
        pd.DataFrame(prior, index=[f"{int(v)}kmh" for v in speeds]).T.round(2).to_string())
    frames = []
    for s in seeds:
        path = cache_dir and os.path.join(cache_dir, "seed%d_%s.pkl" % (s, ckpt.key(
            grid=os.path.basename(grid_path), snr_report_std=snr_report_std, seed=s, **kw)))
        df = ckpt.cached(path, lambda: pd.DataFrame(run(T, test, prior, seed=s, snr_report_std=snr_report_std, **kw)))
        df["seed"] = s
        frames.append(df); log(f"seed {s} done")
    d = pd.concat(frames)
    num = [c for c in ["bler", "goodput_kbit_per_slot", "dmrs_symbols", "worst_speed_bin_bler", "worst_area_bler", "outage_share"] if c in d]
    g = d.groupby(["policy", "group"])[num]
    return d, g.mean(), 1.96 * g.std(ddof=1) / np.sqrt(g.count())

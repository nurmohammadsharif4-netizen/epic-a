"""EPIC-A Part 3: recent published baselines (SALAD; joint Thompson sampling)."""
import itertools, os
import numpy as np
import pandas as pd
import ckpt
import epic_a3c as E
from epic_a2 import Tables

MS = 300
SAL_GRID = dict(rho=(0.25, 1.0, 2.0), p_probe=(0.15, 0.05, 0.01), tau_probe=("default", "10x target"))


def _run(T, grid_path, cache_dir, tag, **args):
    path = cache_dir and os.path.join(cache_dir, "%s_%s.pkl" % (tag, ckpt.key(grid=os.path.basename(grid_path), **args)))
    return ckpt.cached(path, lambda: pd.DataFrame(E.run(T, **args)))


def tune_salad(grid_path, alpha, calib_seeds=range(4), n_users=1000, n_slots=2000, cache_dir=None, log=print):
    T = Tables(grid_path)
    rows = []
    for rho, pp, tp in itertools.product(*SAL_GRID.values()):
        prm = dict(rho=rho, p_probe=pp, tau_probe=0.999 if tp == "default" else min(1.0, 10 * alpha))
        wg, gp = [], []
        for s in calib_seeds:
            d = _run(T, grid_path, cache_dir, "salcal", alpha=alpha, n_users=n_users, n_slots=n_slots, seed=1000 + s,
                     policies=["SALAD + speed-rule DM-RS"], max_session=MS, salad=prm)
            a = d[d.group == "all"].iloc[0]; wg.append(a.worst_group_bler); gp.append(a.goodput_kbit_per_slot)
        rows.append(dict(prm, worst_group_bler=float(np.max(wg)), goodput=float(np.mean(gp))))
        log(f"SALAD {prm}: worst group {np.max(wg):.4f}, goodput {np.mean(gp):.2f}")
    df = pd.DataFrame(rows)
    ok = df[df.worst_group_bler <= alpha]
    best = (ok.sort_values("goodput").iloc[-1] if len(ok) else df.sort_values("worst_group_bler").iloc[0])
    return df, dict(rho=float(best.rho), p_probe=float(best.p_probe), tau_probe=float(best.tau_probe)), len(ok) > 0


def compare(grid_path, alpha, certified, salad_tuned, test_seeds=range(5), n_users=1000, n_slots=2000,
            cache_dir=None, log=print):
    T = Tables(grid_path)
    base = ["OLLA-dmrs3", "OLLA-speed-rule", "SALAD-dmrs3", "SALAD + speed-rule DM-RS", "Joint Thompson sampling"]
    frames = []
    for s in test_seeds:
        com = dict(alpha=alpha, n_users=n_users, n_slots=n_slots, seed=s, max_session=MS)
        d1 = _run(T, grid_path, cache_dir, "cmp", policies=base, **com)
        d2 = _run(T, grid_path, cache_dir, "cmp", policies=["SALAD + speed-rule DM-RS"], salad=salad_tuned, **com).copy()
        d2["policy"] = "SALAD + speed-rule DM-RS (tuned)"
        d3 = _run(T, grid_path, cache_dir, "cmp", policies=["EPIC-A3 + Doppler"], **certified, **com).copy()
        d3["policy"] = "EPIC-A (certified)"
        d = pd.concat([d1, d2, d3]); d["seed"] = s; frames.append(d); log(f"seed {s} done")
    d = pd.concat(frames)
    num = ["bler", "goodput_kbit_per_slot", "dmrs_symbols", "worst_group_bler"]
    g = d.groupby(["policy", "group"], sort=False)[num]
    return d, g.mean(), 1.96 * g.std(ddof=1) / np.sqrt(g.count())

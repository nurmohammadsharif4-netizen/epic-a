"""EPIC-A: HARQ with one Chase-combined retransmission on top of epic_rev.run (paper numbers unchanged)."""
import inspect, os
import numpy as np
import pandas as pd
import ckpt
import epic_rev as R

_src = inspect.getsource(R.run)
_edits = [
    ("session_log=False, diag=False):", "session_log=False, diag=False, harq_gain_db=3.0103):"),
    ("g_err=np.zeros(S), g_n=np.zeros(S),",
     "g_err=np.zeros(S), g_n=np.zeros(S), g_res=np.zeros(S), g_slots=np.zeros(S), g_bitsh=np.zeros(S),"),
    ('            np.add.at(st["g_dmrs"], true_g, T.dmrs_sym[a])\n',
     '            np.add.at(st["g_dmrs"], true_g, T.dmrs_sym[a])\n'
     '            p_res = T.true[true_g, T.idx(snr + harq_gain_db), a, m]\n'
     '            np.add.at(st["g_res"], true_g, fail * p_res)\n'
     '            np.add.at(st["g_slots"], true_g, 1.0 + fail)\n'
     '            np.add.at(st["g_bitsh"], true_g, (1 - fail * p_res) * T.tbs[a, m])\n'),
    ('n=st["g_n"][gi], err=st["g_err"][gi]))',
     'n=st["g_n"][gi], err=st["g_err"][gi], residual_bler=st["g_res"][gi] / n,\n'
     '                            goodput_harq_kbit_per_slot=st["g_bitsh"][gi] / max(st["g_slots"][gi], 1) / 1e3))'),
    ('n=n, err=st["g_err"].sum(),',
     'n=n, err=st["g_err"].sum(), residual_bler=st["g_res"].sum() / n,\n'
     '                 goodput_harq_kbit_per_slot=st["g_bitsh"].sum() / st["g_slots"].sum() / 1e3,'),
]
for _a, _b in _edits:
    assert _src.count(_a) == 1, _a
    _src = _src.replace(_a, _b)
_ns = dict(vars(R))
exec(compile(_src, R.__file__ + " (HARQ)", "exec"), _ns)
run = _ns["run"]


def _job(job):
    path, grid_path, args = job
    return ckpt.cached(path, lambda: pd.DataFrame(run(R.tables(grid_path), **args)))


def runs(grid_path, arg_list, cache_dir, tag="harq", workers=None):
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


def summarize(frames, alpha):
    d = pd.concat(frames, ignore_index=True)
    out = []
    for p, dp in d.groupby("policy", sort=False):
        g = dp[dp.group.astype(str).str.contains("kmh")].groupby("group")
        b, res = g.bler.mean(), g.residual_bler.mean()
        ci = 1.96 * g.bler.std(ddof=1) / np.sqrt(g.bler.count())
        al = dp[dp.group == "all"]
        out.append(dict(policy=p, worst_bler=b.max(), worst_ci=float(ci[b.idxmax()]),
                        verdict="meets" if (b + ci).max() <= alpha else ("misses" if (b - ci).max() > alpha else "not resolved"),
                        worst_residual_bler=res.max(), goodput=al.goodput_kbit_per_slot.mean(),
                        goodput_harq=al.goodput_harq_kbit_per_slot.mean(), dmrs_symbols=al.dmrs_symbols.mean()))
    return pd.DataFrame(out)

"""Cell 11.4 as a script (GPU): EPIC-A deciding from log-BLER tables, decoded, on TDL-D and TDL-C, both
targets, certified settings held fixed (a side check, not certified), against EPIC-A on the paper's
linear tables on the same traffic. The linear runs come from cell 9.3 (TDL-D) and from run_part11_3.py
(TDL-C, its first job), so the log-BLER runs go first. Then the grid-point re-decode (cell 11.5).
Run:  EPIC_ROOT=/kaggle/working/EPIC-A python run_part11_4.py
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kaggle_setup as K
import ckpt, epic_a as L, epic_rev as R, epic_dec as D, epic_logtab as LT, part11_common as P

ROOT = K.prepare_root()
CERT, SAL = K.load_params(ROOT)
print("device:", L.setup(seed=7), flush=True)
OUT = f"{ROOT}/part11_decoded"
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
GRID = {p: f"{ROOT}/stage4b/bler_grid_{p}.npz" for p in ("D30", "C300")}

# ---- 11.4: log-BLER tables
rows = [P.decoded_runs(ROOT, CERT, SAL, p, LT.LogTables(GRID[p]), [R.EPIC], "log").assign(tables="log-BLER")
        for p in ("D30", "C300")]
rows += [P.decoded_runs(ROOT, CERT, SAL, p, R.tables(GRID[p]), [R.EPIC], "lin").assign(tables="linear (paper)")
         for p in ("D30", "C300")]
res = pd.concat(rows, ignore_index=True)
res.to_csv(f"{OUT}/logbler_check.csv", index=False)
print(res.round(4).to_string(index=False), flush=True)
dec = res[res.outcomes == "decoded"].set_index(["profile", "target", "tables"])
for p in ("D30", "C300"):
    for a in (0.1, 0.01):
        lo, li = dec.loc[(p, a, "log-BLER")], dec.loc[(p, a, "linear (paper)")]
        print(f"{p} target {a}: decoded goodput log vs linear {100 * (lo.goodput / li.goodput - 1):+.2f}%, "
              f"worst group {lo.worst_bler:.4f} ({lo.verdict}) vs {li.worst_bler:.4f}", flush=True)

# ---- 11.5: re-decode grid points in the operating range
N_CELLS, N_SLOTS, BATCH = 60, 2048, 512
g_rows = []
for p in ("D30", "C300"):
    T = R.tables(GRID[p]); dc = D.Decoder(T, p)
    bler = np.load(GRID[p])["bler"]; snrs = np.array(T.cfg["snr_db"])
    cells = np.argwhere((bler >= 0.005) & (bler <= 0.15))
    pick = cells[np.random.default_rng(11).choice(len(cells), min(N_CELLS, len(cells)), replace=False)]
    print(f"{p}: {len(cells)} grid cells in range, decoding {len(pick)}", flush=True)
    for i, (s, q, a, m) in enumerate(pick):
        def one():
            return sum(dc(np.full(BATCH, s), np.full(BATCH, snrs[q], float), np.full(BATCH, a), np.full(BATCH, m)).sum()
                       for _ in range(N_SLOTS // BATCH))
        err = ckpt.cached(f"{OUT}/ckpt/grid_{p}_{s}_{q}_{a}_{m}.pkl", one)
        g_rows.append(dict(profile=p, speed_kmh=T.cfg["speeds_kmh"][s], snr_db=snrs[q], add_pos=T.cfg["dmrs_add_pos"][a],
                           mcs=T.cfg["mcs"][m], table_bler=bler[s, q, a, m], decoded_bler=err / N_SLOTS, slots=N_SLOTS))
        if (i + 1) % 20 == 0:
            print(f"  {p}: {i + 1}/{len(pick)}", flush=True)
g = pd.DataFrame(g_rows)
g.to_csv(f"{OUT}/grid_point_redecode.csv", index=False)
g["band"] = pd.cut(g.table_bler, [0.005, 0.02, 0.05, 0.15], include_lowest=True)
summ = g.groupby(["profile", "band"], observed=True).apply(lambda x: pd.Series(dict(
    cells=len(x), table_mean=x.table_bler.mean(), decoded_mean=x.decoded_bler.mean(),
    ratio=x.decoded_bler.sum() / x.table_bler.sum()))).reset_index()
summ.to_csv(f"{OUT}/grid_point_summary.csv", index=False)
print(summ.round(4).to_string(index=False), flush=True)
print("pooled decoded / table ratio:", g.groupby("profile").apply(lambda x: x.decoded_bler.sum() / x.table_bler.sum()).round(3).to_dict(), flush=True)

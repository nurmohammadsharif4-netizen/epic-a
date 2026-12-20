"""Cell 11.3 as a script (GPU): the fully decoded comparison on TDL-C 300 ns (NLoS), both targets.
Order: EPIC-A, Joint TS, SALAD (Doppler rule), SALAD (speed rule); OLLA only with EPIC_OLLA=1.
Run:  EPIC_ROOT=/kaggle/working/EPIC-A python run_part11_3.py
"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kaggle_setup as K
import epic_a as L, epic_rev as R, part11_common as P

ROOT = K.prepare_root()
CERT, SAL = K.load_params(ROOT)
print("device:", L.setup(seed=7), flush=True)
T = R.tables(f"{ROOT}/stage4b/bler_grid_C300.npz")
order = [R.EPIC, "Joint Thompson sampling", "SALAD + Doppler DM-RS", "SALAD + speed-rule DM-RS"]
if os.environ.get("EPIC_OLLA") == "1":
    order += ["OLLA-speed-rule", "OLLA + Doppler DM-RS"]
res = pd.concat([P.decoded_runs(ROOT, CERT, SAL, "C300", T, [p], "lin") for p in order], ignore_index=True)
res = res.sort_values(["target", "policy", "outcomes"], ascending=[False, True, True])
res.to_csv(f"{ROOT}/part11_decoded/decoded_comparison_C300.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.round(4).to_string(index=False), flush=True)

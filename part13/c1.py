# Cell 13.1 (about a minute): fetch the modules, build a patched copy of epic_rev (epic_rev13.py) and load
# the certified EPIC-A settings and the tuned SALAD settings. Part 13 writes only to EPIC-A/part13_review,
# so it can run in a second Colab tab while Part 12 runs.
# The patch adds two things and changes nothing else:
#   start_offset   the offset (dB) OLLA and SALAD start every session from (the original always starts at 0)
#   robust=False   EPIC-A variants without the worst-plausible-group score, for the remove-one ablation
import os, sys, json, importlib, urllib.request, time
ROOT = '/content/drive/MyDrive/EPIC-A'
BASE = 'https://raw.githubusercontent.com/nurmohammadsharif4-netizen/epic-a/main/'
for m in ['ckpt', 'epic_a2', 'epic_a3c', 'epic_a6', 'epic_rev', 'epic_bv2x']:
    if not os.path.exists(f'{m}.py'):
        urllib.request.urlretrieve(BASE + f'{m}.py', f'{m}.py')
src = open('epic_rev.py').read()
PATCH = [
    ('session_log=False, diag=False):', 'session_log=False, diag=False, start_offset=0.0):'),
    ('        st["off"][idx] = 0.0\n', '        st["off"][idx] = start_offset if sp["kind"] == "olla" else 0.0\n'),
    ('st["sd"][idx] = 0.0; st["sE"]', 'st["sd"][idx] = start_offset; st["sE"]'),
    ('raise ValueError("only the robust EPIC-A policies are supported here")', 'pass'),
    ('risk = E.risk_of(w, rep_tab, True, delta)', 'risk = E.risk_of(w, rep_tab, sp["robust"], delta)'),
]
for old, new in PATCH:
    assert src.count(old) == 1, f'epic_rev.py changed, patch not found: {old}'
    src = src.replace(old, new)
src += '''
# remove-one ablation of EPIC-A ("EPIC-A3 + Doppler"): each variant drops exactly one part
SPECS.update({
    "EPIC-A - robust score":  dict(kind="epic", prior="tempered", robust=False, detector=True, doppler=True),
    "EPIC-A - burst detector": dict(kind="epic", prior="tempered", robust=True, detector=False, doppler=True),
    "EPIC-A - Doppler":       dict(kind="epic", prior="tempered", robust=True, detector=True, doppler=False),
    "EPIC-A - speed hint":    dict(kind="epic", prior="flat", robust=True, detector=True, doppler=True),
})
'''
open('epic_rev13.py', 'w').write(src)
import numpy as np, pandas as pd
from IPython.display import display
import epic_a6 as X, epic_rev13 as R, epic_bv2x as V
for mod in (X, R, V):
    importlib.reload(mod)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
GRID = {'D30': f'{ROOT}/stage4b/bler_grid_D30.npz', 'C300': f'{ROOT}/stage4b/bler_grid_C300.npz'}
cert = json.load(open(f'{ROOT}/stage5a/certified.json'))
CERT = {(p, a): {k: v for k, v in cert[f'{a}_{p}'].items() if k != 'passed'} for p in GRID for a in (0.1, 0.01)}
SAL = {}
for p in GRID:
    for a in (0.1, 0.01):
        _, SAL[(p, a)], _ = X.tune_salad(GRID[p], a, cache_dir=f'{ROOT}/part3_baselines/ckpt', log=lambda *x: None)
OUT13 = f'{ROOT}/part13_review'; CK13 = f'{OUT13}/ckpt'; os.makedirs(CK13, exist_ok=True)
TEST = range(5)                      # the test seeds of the paper's tables
print(os.cpu_count(), 'CPU cores')
print('certified EPIC-A settings:', CERT)

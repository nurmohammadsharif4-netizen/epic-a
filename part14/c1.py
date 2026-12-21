# Cell 14.1 (about a minute): fetch the modules, build a patched copy of epic_rev (epic_rev14.py), and load
# the certified EPIC-A settings and the tuned SALAD settings. Part 14 writes only to EPIC-A/part14_review.
# The patch only adds options; with them left at their defaults every run is the original simulator:
#   start_offset       offset (dB) OLLA and SALAD start every session from (as in Part 13)
#   robust=False       EPIC-A variant without the worst-plausible-group score (as in Part 13)
#   bl_det             burst detector for OLLA/SALAD: after k of the last W slots fail, lower the offset by bl_det dB
#   trace_user/force   record one user's slots (posterior, threshold, detector) and force its speed group
import os, sys, json, importlib, urllib.request, time
ROOT = '/content/drive/MyDrive/EPIC-A'
BASE = 'https://raw.githubusercontent.com/nurmohammadsharif4-netizen/epic-a/main/'
for m in ['ckpt', 'epic_a2', 'epic_a3c', 'epic_a6', 'epic_rev']:
    if not os.path.exists(f'{m}.py'):
        urllib.request.urlretrieve(BASE + f'{m}.py', f'{m}.py')
src = open('epic_rev.py').read()
PATCH = [
    ('session_log=False, diag=False):',
     'session_log=False, diag=False, start_offset=0.0, bl_det=0.0, trace_user=None, force=()):'),
    ('        st["off"][idx] = 0.0\n', '        st["off"][idx] = start_offset if sp["kind"] == "olla" else 0.0\n'),
    ('st["sd"][idx] = 0.0; st["sE"]', 'st["sd"][idx] = start_offset; st["sE"]'),
    ('raise ValueError("only the robust EPIC-A policies are supported here")', 'pass'),
    ('risk = E.risk_of(w, rep_tab, True, delta)', 'risk = E.risk_of(w, rep_tab, sp["robust"], delta)'),
    # forced speed group of the traced user (applied after the random speed changes)
    ('            true_g[ch] = np.clip(true_g[ch] + rng.choice([-1, 1], ch.sum()), 0, S - 1)\n',
     '            true_g[ch] = np.clip(true_g[ch] + rng.choice([-1, 1], ch.sum()), 0, S - 1)\n'
     '        for (fu, ft, fg) in force:\n'
     '            if t >= ft:\n'
     '                true_g[fu] = fg\n'),
    # OLLA: optional burst detector
    ('                st["off"] += np.where(fail > 0, -step_down, step_up)\n                continue\n',
     '                st["off"] += np.where(fail > 0, -step_down, step_up)\n'
     '                if bl_det > 0:\n'
     '                    st["nack"][:, slot_pos] = fail\n'
     '                    bb = st["nack"].sum(1) >= det_k\n'
     '                    st["off"][bb] -= bl_det; st["nack"][bb] = 0.0\n'
     '                continue\n'),
    # SALAD: optional burst detector
    ('                st["hc"] = np.minimum(st["hc"] + 1, SAL["T"])\n                continue\n',
     '                st["hc"] = np.minimum(st["hc"] + 1, SAL["T"])\n'
     '                if bl_det > 0:\n'
     '                    st["nack"][:, slot_pos] = fail\n'
     '                    bb = st["nack"].sum(1) >= det_k\n'
     '                    st["sd"][bb] -= bl_det; st["nack"][bb] = 0.0\n'
     '                continue\n'),
    # trace of one user (EPIC-A only), after the detector step
    ('                    st["nack"][burst] = 0.0\n',
     '                    st["nack"][burst] = 0.0\n'
     '            if trace_user is not None and p == policies[0]:\n'
     '                u = trace_user\n'
     '                TRACE.append(dict(t=t, group=int(true_g[u]), snr=float(snr[u]), a=int(a[u]), m=int(m[u]),\n'
     '                                  fail=int(fail[u]), lam=float(st["lam"][u]),\n'
     '                                  burst=bool(sp["detector"] and burst[u]),\n'
     '                                  **{f"w{g}": float(w[u, g]) for g in range(S)}))\n'),
]
for old, new in PATCH:
    assert src.count(old) == 1, f'epic_rev.py changed, patch not found: {old[:60]}'
    src = src.replace(old, new)
src += '''
TRACE = []
SPECS.update({
    "EPIC-A - robust score":  dict(kind="epic", prior="tempered", robust=False, detector=True, doppler=True),
})
'''
open('epic_rev14.py', 'w').write(src)
import numpy as np, pandas as pd
from IPython.display import display
import epic_a6 as X, epic_rev14 as R
for mod in (X, R):
    importlib.reload(mod)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
GRID = {'D30': f'{ROOT}/stage4b/bler_grid_D30.npz', 'C300': f'{ROOT}/stage4b/bler_grid_C300.npz'}
cert = json.load(open(f'{ROOT}/stage5a/certified.json'))
CERT = {(p, a): {k: v for k, v in cert[f'{a}_{p}'].items() if k != 'passed'} for p in GRID for a in (0.1, 0.01)}
SAL = {}
for p in GRID:
    for a in (0.1, 0.01):
        _, SAL[(p, a)], _ = X.tune_salad(GRID[p], a, cache_dir=f'{ROOT}/part3_baselines/ckpt', log=lambda *x: None)
OUT14 = f'{ROOT}/part14_review'; CK14 = f'{OUT14}/ckpt'; os.makedirs(CK14, exist_ok=True)
TEST = range(5)
print(os.cpu_count(), 'CPU cores')

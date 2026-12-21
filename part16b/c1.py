# Cell 16b.1 (about a minute): fetch the modules, build epic_rev14.py exactly as in Part 14, then patch it again
# into epic_rev15.py, and load the certified EPIC-A and tuned SALAD settings. Part 16 writes only to
# EPIC-A/part16b_review. Every patch only adds options; left at their defaults, each run is the original simulator.
# Part 14 options:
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
# Part 15 options (epic_rev15.py):
#   harq_delay         HARQ outcome of slot t is known only at slot t + harq_delay (outcomes of a session that
#                      has since ended are dropped)
#   int_p, int_len,    bursty interference the SNR report does not see: on a fraction int_p of slots, bursts of
#   int_inr            int_len slots on average, INR drawn uniformly from int_inr dB at each burst
#   "Posterior TS + LTT"          Posterior TS with EPIC-A's online threshold (eta, lam0) and burst detector
#   "EPIC-A + cell bias tracker"  EPIC-A that subtracts a report bias estimated from all users' HARQ outcomes:
#                                 b += track_step_cell * mean(predicted BLER - outcome), every slot
#   "EPIC-A + user bias tracker"  the same per user and session, with step track_step
#   certify_sessions(..., policy=...)  certifies any of these by the same learn-then-test procedure
src = open('epic_rev14.py').read()          # Part 15 patch starts here
OLD_UPD = src[src.index('            if sp["kind"] == "olla":\n                st["off"] += np.where'):src.index('            if trace_user is not None and p == policies[0]:')]
NEW_UPD = '''            if harq_delay > 0:                       # HARQ outcome known only harq_delay slots later
                Q = st.setdefault("q", [])
                Q.append((fail, a, m, rt, dop, slot_pos, b_used if sp["kind"] == "salad" else None,
                          pp if sp.get("track") else None, start.copy()))
                if len(Q) <= harq_delay:
                    continue
                fail, a, m, rt_d, dop_d, slot_d, b_used, pp, st0 = Q.pop(0)
                ok_u = st0 == start                  # drop outcomes of a session that has since ended
            else:
                rt_d, dop_d, slot_d, ok_u = rt, dop, slot_pos, None
            V = (lambda x: x) if ok_u is None else (lambda x: np.where(ok_u.reshape((-1,) + (1,) * (np.ndim(x) - 1)), x, 0.0))
            if sp["kind"] == "olla":
                st["off"] += V(np.where(fail > 0, -step_down, step_up))
                if bl_det > 0:
                    st["nack"][:, slot_d] = V(fail)
                    bb = st["nack"].sum(1) >= det_k
                    st["off"][bb] -= bl_det; st["nack"][bb] = 0.0
                continue
            if sp["kind"] == "salad":
                st["sd"] += V(SAL["eps"] / np.clip(sal_s[a, m], 0.5, 10) * (b_used - fail))
                st["sE"] += V(alpha - fail)
                st["hb"] = np.roll(st["hb"], 1, 1); st["hn"] = np.roll(st["hn"], 1, 1)
                st["hb"][:, 0] = b_used; st["hn"][:, 0] = fail
                st["hc"] = np.minimum(st["hc"] + 1, SAL["T"])
                if bl_det > 0:
                    st["nack"][:, slot_d] = V(fail)
                    bb = st["nack"].sum(1) >= det_k
                    st["sd"][bb] -= bl_det; st["nack"][bb] = 0.0
                continue
            if sp["kind"] != "ts" or sp.get("lam"):
                st["lam"] = np.minimum(st["lam"] + V(eta * (alpha - fail)), 1.0)
            if sp.get("track") == "user":
                st["bh"] = np.clip(st["bh"] + track_step * V(pp - fail), -10, 10)
            elif sp.get("track") == "cell":
                st["bh"][:] = np.clip(st["bh"][0] + track_step_cell * V(pp - fail).mean(), -10, 10)
            lik = np.clip(rt_d[rows, :, a, m], 1e-3, 1 - 1e-3)
            ll = np.where(fail[:, None] > 0, np.log(lik), np.log1p(-lik))
            if sp["doppler"]:
                has = (T.dmrs_sym[a] >= 2)[:, None]
                ll = ll + np.where(has, -0.5 * ((dop_d[:, None] - logv[None]) / doppler_std) ** 2, 0.0)
            st["logpost"] = forget * st["logpost"] + (1 - forget) * st["logprior"] + V(ll)
            if sp["detector"]:
                st["nack"][:, slot_d] = V(fail)
                burst = st["nack"].sum(1) >= det_k
                if burst.any():
                    st["logpost"][burst] = np.log(1.0 / S)
                    lb = st["lam"][burst]
                    st["lam"][burst] = np.where(lb > 0, lb * reset_factor, lb)
                    st["nack"][burst] = 0.0
'''
PATCH = [
    (OLD_UPD, NEW_UPD),
    ('trace_user=None, force=()):',
     'trace_user=None, force=(), harq_delay=0, int_p=0.0, int_len=20, int_inr=(0.0, 6.0),\n'
     '        track_step=1.0, track_step_cell=2.0):'),
    # interference: bursty, per user, not seen by the SNR report
    ('    buf = None                                           # past SNRs, for the report delay\n',
     '    buf = None                                           # past SNRs, for the report delay\n'
     '    rng_i = np.random.default_rng(seed + 9191)          # interference randomness: never shifts the main stream\n'
     '    i_on = np.zeros(n_users, bool); i_pen = np.zeros(n_users)\n'),
    ('        qt, qr = T.idx(snr), T.idx(rep)\n',
     '        if int_p > 0:\n'
     '            u_i = rng_i.random(n_users)\n'
     '            stop = i_on & (u_i < 1.0 / int_len)\n'
     '            go = ~i_on & (u_i < int_p / (1 - int_p) / int_len)\n'
     '            i_on = (i_on & ~stop) | go\n'
     '            inr = rng_i.uniform(*int_inr, n_users)\n'
     '            i_pen = np.where(go, 10 * np.log10(1 + 10 ** (inr / 10)), i_pen)\n'
     '            qt, qr = T.idx(snr - np.where(i_on, i_pen, 0.0)), T.idx(rep)\n'
     '        else:\n'
     '            qt, qr = T.idx(snr), T.idx(rep)\n'),
    # per-policy table (bias tracker), Posterior TS with a threshold
    ('            st, sp = pol[p], SPECS[p]\n            risk = None\n',
     '            st, sp = pol[p], SPECS[p]\n            risk = None\n'
     '            rt = rep_tab if not sp.get("track") else T.rep[:, T.idx(rep + st["bh"])].transpose(1, 0, 2, 3)\n'),
    ('                tab = rep_tab[rows, gs]\n                a_des, m_ts = _select(tab, np.full(n_users, alpha), T.tbs)\n',
     '                tab = rt[rows, gs]\n                thr_ts = st["lam"] if sp.get("lam") else np.full(n_users, alpha)\n'
     '                a_des, m_ts = _select(tab, thr_ts, T.tbs)\n'),
    ('_select(np.where(mask[:, :, None], tab, np.inf), np.full(n_users, alpha), T.tbs)',
     '_select(np.where(mask[:, :, None], tab, np.inf), thr_ts, T.tbs)'),
    ('risk = E.risk_of(w, rep_tab, sp["robust"], delta)', 'risk = E.risk_of(w, rt, sp["robust"], delta)'),
    ('                a, m = _select(rk, st["lam"], T.tbs)\n',
     '                a, m = _select(rk, st["lam"], T.tbs)\n'
     '                if sp.get("track"):\n'
     '                    pp = (w * rt[rows, :, a, m]).sum(1)          # predicted BLER of the choice\n'),
    ('        if sp["kind"] == "ts":\n            st["logprior"][idx] = np.log(1.0 / S); st["logpost"][idx] = np.log(1.0 / S)\n',
     '        if sp["kind"] == "ts":\n            st["logprior"][idx] = np.log(1.0 / S); st["logpost"][idx] = np.log(1.0 / S)\n'
     '            if sp.get("lam"):\n                st["lam"][idx] = lam_start\n'
     '        if sp.get("track") == "user":\n            st["bh"][idx] = 0.0\n'),
    ('                    hn=np.zeros((n_users, SAL["T"])), hc=np.zeros(n_users))',
     '                    hn=np.zeros((n_users, SAL["T"])), hc=np.zeros(n_users), bh=np.zeros(n_users))'),
    ('delta_ltt=0.05, configs=None, log=print, **kw):', 'delta_ltt=0.05, configs=None, log=print, policy=EPIC, **kw):'),
    ('session_log=True, seed=1000 + s,\n                     policies=[EPIC],', 'session_log=True, seed=1000 + s,\n                     policies=[policy],'),
]
for old, new in PATCH:
    assert src.count(old) == 1, f'epic_rev14.py changed, patch not found: {old[:70]}'
    src = src.replace(old, new)
src += '''
SPECS.update({
    "Posterior TS + LTT":           dict(kind="ts", prior="flat", robust=False, detector=True, doppler=True, lam=True),
    "EPIC-A + cell bias tracker":   dict(kind="epic", prior="tempered", robust=True, detector=True, doppler=True, track="cell"),
    "EPIC-A + user bias tracker":   dict(kind="epic", prior="tempered", robust=True, detector=True, doppler=True, track="user"),
})
'''
open('epic_rev15.py', 'w').write(src)

# Part 16b option (epic_rev16.py): widen_up, a delay-aware score. With late feedback the user may already have
# moved to the next faster speed class, so the score also covers the next faster class of every plausible group.
src = open('epic_rev15.py').read()
for old, new in [
    ('track_step=1.0, track_step_cell=2.0):', 'track_step=1.0, track_step_cell=2.0, widen_up=False):'),
    ('                risk = E.risk_of(w, rt, sp["robust"], delta)\n',
     '                risk = E.risk_of(w, rt, sp["robust"], delta)\n'
     '                if widen_up:\n'
     '                    up = np.eye(S, dtype=bool) | np.eye(S, k=1, dtype=bool)\n'
     '                    wu = (plaus[:, :, None] & up[None]).any(1)\n'
     '                    risk = np.where(wu[:, :, None, None], rt, -np.inf).max(1)\n'),
]:
    assert src.count(old) == 1, old[:60]
    src = src.replace(old, new)
open('epic_rev16.py', 'w').write(src)
import numpy as np, pandas as pd
from IPython.display import display
import epic_a6 as X, epic_rev16 as R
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
OUT16 = f'{ROOT}/part16b_review'; CK16 = f'{OUT16}/ckpt'; os.makedirs(CK16, exist_ok=True)
TEST = range(5)
print(os.cpu_count(), 'CPU cores; epic_rev15 ready')

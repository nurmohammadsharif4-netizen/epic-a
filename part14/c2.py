# Cell 14.2 (CPU, about 1 to 2 hours). Review point 2: give the baselines the same wrapper as EPIC-A.
# OLLA and SALAD with the Doppler DM-RS rule at 1%, tuned and certified by learn-then-test exactly like EPIC-A:
# 12 settings = start offset {-2, -4, -6} dB x internal target a' {0.003, 0.001} x burst detector {off, on},
# where "on" is EPIC-A's detector (3 of 10 NACKs) lowering the offset by 3 dB. Same slot-weighted statistic,
# same bound, delta = 0.05 over 12 settings x 4 groups, 16 FRESH calibration seeds 8000-8015. The certified
# setting (highest calibration goodput among those that pass) is then run on the test seeds 0-4.
import itertools
BLP = ['OLLA + Doppler DM-RS', 'SALAD + Doppler DM-RS']
a, N = 0.01, R.MS
CONFS = [dict(start_offset=o, alpha_int=ap, bl_det=d) for o, ap, d in itertools.product((-2.0, -4.0, -6.0), (0.003, 0.001), (0.0, 3.0))]
def args_of(prof, c, seed, log=True):
    x = dict(alpha=c['alpha_int'], n_users=1000, n_slots=2000, seed=seed, policies=BLP, salad=SAL[(prof, a)],
             start_offset=c['start_offset'], bl_det=c['bl_det'], max_session=N)
    if log:
        x['session_log'] = True
    return x
rows, test_rows = [], []
for prof in ('D30', 'C300'):
    T = R.tables(GRID[prof]); names = [f'{int(v)}kmh' for v in T.cfg['speeds_kmh']]
    d_each = 0.05 / (len(CONFS) * len(names))
    for i, c in enumerate(CONFS):
        fr = R.runs(GRID[prof], [args_of(prof, c, 1000 + s) for s in range(7000, 7016)], CK14, tag='bltt')
        for p in BLP:
            al = [f[(f.group == 'all') & (f.policy == p)].iloc[0] for f in fr]
            # session errors are counted against the real target a, not the internal one
            b = R.session_bound([x['sessions'] for x in al], a, N, d_each, names, 1000, 16, 2000)
            rows.append(dict(profile=prof, policy=p, **c, bound_bler=b.ucb_bler.max(), ucb_y=b.ucb_y.max(),
                             worst_slot_bler=b.slot_bler.max(), goodput=float(np.mean([x.goodput_kbit_per_slot for x in al]))))
        print(prof, f'setting {i + 1}/{len(CONFS)} done', flush=True)
cal = pd.DataFrame(rows)
cal.to_csv(f'{OUT14}/p2_baseline_ltt_calibration.csv', index=False)
for prof in ('D30', 'C300'):
    for p in BLP:
        c = cal[(cal.profile == prof) & (cal.policy == p)]
        ok = c[c.ucb_y <= 0]
        pick = (ok if len(ok) else c.nsmallest(1, 'ucb_y')).sort_values('goodput').iloc[-1]
        conf = dict(start_offset=pick.start_offset, alpha_int=pick.alpha_int, bl_det=pick.bl_det)
        x = [dict(args_of(prof, conf, s, log=False), policies=[p]) for s in TEST]
        sm = R.summarize(R.runs(GRID[prof], x, CK14, tag='bltt'), dict(profile=prof), a)
        sm['certified'], sm['bound_bler'] = bool(len(ok)), pick.bound_bler
        for k, v in conf.items():
            sm[k] = v
        test_rows.append(sm)
blt = pd.concat(test_rows, ignore_index=True)
blt.to_csv(f'{OUT14}/p2_baseline_ltt_test.csv', index=False)
print('passing settings per baseline:'); display(cal[cal.ucb_y <= 0].groupby(['profile', 'policy']).size())
display(blt[['profile', 'policy', 'certified', 'bound_bler', 'start_offset', 'alpha_int', 'bl_det', 'worst_bler',
             'worst_ci', 'goodput', 'verdict']].round(4))

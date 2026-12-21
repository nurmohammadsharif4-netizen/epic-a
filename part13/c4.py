# Cell 13.4 (CPU, about 1 to 1.5 hours). Point 6: do the baselines gain from a tuned starting point?
# At 1%, OLLA and SALAD (speed rule and Doppler rule) start every session from an offset of 0, -2, -4 or
# -6 dB, with internal target a' in {0.01, 0.003, 0.001, 0.0005}. For each baseline, the (offset, a') with
# the highest goodput whose worst group meets 1% on calibration seeds 7000-7002 (fresh) is picked; if none
# meets it, the one with the lowest worst group. The pick is then reported on the test seeds 0-4.
BL = ['OLLA-speed-rule', 'OLLA + Doppler DM-RS', 'SALAD + speed-rule DM-RS', 'SALAD + Doppler DM-RS']
OFFS, APS, CAL = (0.0, -2.0, -4.0, -6.0), (0.01, 0.003, 0.001, 0.0005), range(7000, 7003)
a = 0.01
cal_rows, test_rows = [], []
for prof in ('D30', 'C300'):
    for off in OFFS:
        for ap in APS:
            args = [dict(alpha=ap, n_users=1000, n_slots=2000, seed=s, policies=BL, salad=SAL[(prof, a)],
                         **({'start_offset': off} if off else {})) for s in CAL]
            sm = R.summarize(R.runs(GRID[prof], args, CK13, tag='off'), dict(profile=prof, offset_db=off, internal_target=ap))
            cal_rows.append(sm)
        print(prof, 'offset', off, 'done', flush=True)
cal = pd.concat(cal_rows, ignore_index=True)
for prof in ('D30', 'C300'):
    for p in BL:
        c = cal[(cal.profile == prof) & (cal.policy == p)]
        ok = c[c.worst_bler <= a]
        pick = (ok.sort_values('goodput').iloc[-1] if len(ok) else c.sort_values('worst_bler').iloc[0])
        off, ap = float(pick.offset_db), float(pick.internal_target)
        args = [dict(alpha=ap, n_users=1000, n_slots=2000, seed=s, policies=[p], salad=SAL[(prof, a)],
                     **({'start_offset': off} if off else {})) for s in TEST]
        sm = R.summarize(R.runs(GRID[prof], args, CK13, tag='off'), dict(profile=prof), a)
        sm['offset_db'], sm['internal_target'], sm['met_on_calibration'] = off, ap, bool(len(ok))
        test_rows.append(sm)
cal.to_csv(f'{OUT13}/p6_start_offset_calibration.csv', index=False)
off13 = pd.concat(test_rows, ignore_index=True)
off13.to_csv(f'{OUT13}/p6_start_offset_test.csv', index=False)
print('lowest worst-group BLER on calibration, per baseline:')
display(cal.loc[cal.groupby(['profile', 'policy']).worst_bler.idxmin(),
                ['profile', 'policy', 'offset_db', 'internal_target', 'worst_bler', 'goodput']].round(4))
print('picked setting, on the test seeds:')
display(off13[['profile', 'policy', 'offset_db', 'internal_target', 'met_on_calibration', 'worst_group',
               'worst_bler', 'worst_ci', 'goodput', 'verdict']].round(4))

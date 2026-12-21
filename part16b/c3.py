# Cell 16b.3 (CPU, about 40 minutes). Certify the picked variant at 1% with the 4-slot HARQ delay in the
# calibration sessions: eta in {0, 0.25} x alpha, lam0 in {0.25, 0.75} x alpha, its other settings fixed,
# delta = 0.05 over 4 settings x 4 groups, 16 FRESH seeds 17000-17015. Then test seeds 0-4 with delay 4, 2 and 0.
v = {k: x for k, x in VAR[PICK].items() if k not in ('robust_lam0', 'eta')}
g = v.pop('reset_factor', 0.8)
conf = [(e, l, g) for e in (0.0, 0.0025) for l in (0.0025, 0.0075)]
rows = []
for prof in ('D30', 'C300'):
    t0 = time.time()
    df, best, ok = R.certify_sessions(GRID[prof], a, CK16, calib_seeds=range(16000, 16016), configs=conf,
                                      log=lambda *x: None, harq_delay=4, **v)
    b = df[df.worst_ucb_y <= 0].sort_values('goodput').iloc[-1] if ok else df.sort_values('worst_ucb_y').iloc[0]
    r = dict(profile=prof, variant=PICK, certified=bool(ok), **best, bound_bler=b.worst_ucb_bler)
    for d in (4, 2, 0):
        sm = R.summarize(R.runs(GRID[prof], [dict(alpha=a, n_users=1000, n_slots=2000, seed=s, policies=[R.EPIC],
                                                  harq_delay=d, **best, **v) for s in TEST], CK16, tag='mit'), None, a).iloc[0]
        r[f'worst_d{d}'], r[f'ci_d{d}'], r[f'goodput_d{d}'] = sm.worst_bler, sm.worst_ci, sm.goodput
    rows.append(r); print(r, f'{time.time() - t0:.0f} s', flush=True)
mit = pd.DataFrame(rows); mit.to_csv(f'{OUT16}/p4_widen_certified.csv', index=False)
display(mit.round(4))

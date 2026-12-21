# Cell 15.2 (CPU, about 40 minutes). Review point 1: Posterior TS with EPIC-A's wrapper and detector.
# "Posterior TS + LTT" samples a speed group from the same posterior as EPIC-A, but keeps EPIC-A's online
# threshold (eta, lam0, gamma) in place of the fixed target and EPIC-A's burst detector (3 of 10 NACKs).
# It is certified at 1% exactly like EPIC-A: 8 settings (eta in {0.25, 1} x alpha, lam0 in {0.25, 0.5, 0.75, 1}
# x alpha, gamma = 0.8 as certified for EPIC-A at 1%), delta = 0.05 over 8 settings x 4 groups, 16 FRESH seeds 11000-11015. The
# certified setting is then run on test seeds 0-4 next to EPIC-A with its own certified setting.
TSW = 'Posterior TS + LTT'
a = 0.01
rows = []
for prof in ('D30', 'C300'):
    t0 = time.time()
    df, best, ok = R.certify_sessions(GRID[prof], a, CK15, calib_seeds=range(10000, 10016), eta_mult=(0.25, 1.0),
                                      lam0_mult=(0.25, 0.5, 0.75, 1.0), resets=(0.8,), policy=TSW,
                                      log=lambda *x: None)
    df.to_csv(f'{OUT15}/p1_ts_ltt_calibration_{prof}.csv', index=False)
    b = df[df.worst_ucb_y <= 0].sort_values('goodput').iloc[-1] if ok else df.sort_values('worst_ucb_y').iloc[0]
    ts = R.summarize(R.runs(GRID[prof], [dict(alpha=a, n_users=1000, n_slots=2000, seed=s, policies=[TSW], **best)
                                         for s in TEST], CK15, tag='tsw'), None, a).iloc[0]
    ep = R.summarize(R.runs(GRID[prof], [dict(alpha=a, n_users=1000, n_slots=2000, seed=s, policies=[R.EPIC],
                                              **CERT[(prof, a)]) for s in TEST], CK15, tag='tsw'), None, a).iloc[0]
    rows.append(dict(profile=prof, certified=bool(ok), passing_settings=int((df.worst_ucb_y <= 0).sum()), **best,
                     bound_bler=b.worst_ucb_bler, ts_worst=ts.worst_bler, ts_ci=ts.worst_ci, ts_goodput=ts.goodput,
                     ts_verdict=ts.verdict, epic_worst=ep.worst_bler, epic_goodput=ep.goodput,
                     goodput_gap_pct=100 * (ep.goodput / ts.goodput - 1)))
    print(rows[-1], f'{time.time() - t0:.0f} s', flush=True)
tsw = pd.DataFrame(rows)
tsw.to_csv(f'{OUT15}/p1_ts_with_wrapper.csv', index=False)
display(tsw.round(4))

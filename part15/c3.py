# Cell 15.3 (CPU, about 1 hour). Review point 4: delayed HARQ feedback.
# The decision for slot t uses outcomes up to slot t - 1 - d. All methods use the delayed outcomes (posterior,
# threshold, detector, OLLA and SALAD offsets). d = 2 and 4 slots (1 and 2 ms at 0.5 ms slots), certified
# settings from clean feedback, both profiles and targets, test seeds 0-4. Then, at 1% with d = 4, EPIC-A is
# re-certified with the delay in the calibration sessions (4 settings, 16 FRESH seeds 13000-13015).
out = []
for prof in ('D30', 'C300'):
    for a in (0.1, 0.01):
        for d in (0, 2, 4):
            fr = R.runs(GRID[prof], [R._common(a, CERT[(prof, a)], SAL[(prof, a)], s, harq_delay=d) for s in TEST],
                        CK15, tag='harq')
            out.append(R.summarize(fr, dict(profile=prof, target=a, harq_delay=d), a))
        print(prof, a, 'done', flush=True)
hq = pd.concat(out, ignore_index=True)
hq.to_csv(f'{OUT15}/p4_harq_delay.csv', index=False)
display(hq[['profile', 'target', 'harq_delay', 'policy', 'worst_bler', 'worst_ci', 'goodput', 'verdict']].round(4))
rows = []
for prof in ('D30', 'C300'):
    a = 0.01
    df, best, ok = R.certify_sessions(GRID[prof], a, CK15, calib_seeds=range(12000, 12016), eta_mult=(0.25, 1.0),
                                      lam0_mult=(0.25, 0.5), resets=(0.8,), log=lambda *x: None, harq_delay=4)
    b = df[df.worst_ucb_y <= 0].sort_values('goodput').iloc[-1] if ok else df.sort_values('worst_ucb_y').iloc[0]
    sm = R.summarize(R.runs(GRID[prof], [dict(alpha=a, n_users=1000, n_slots=2000, seed=s, policies=[R.EPIC],
                                              harq_delay=4, **best) for s in TEST], CK15, tag='harq'), None, a).iloc[0]
    rows.append(dict(profile=prof, certified=bool(ok), **best, bound_bler=b.worst_ucb_bler, worst=sm.worst_bler,
                     ci=sm.worst_ci, goodput=sm.goodput, verdict=sm.verdict))
    print(rows[-1], flush=True)
hqc = pd.DataFrame(rows); hqc.to_csv(f'{OUT15}/p4_harq_delay_recertified.csv', index=False)
display(hqc.round(4))

# Cell 14.3 (CPU, about 2 to 3 hours). Review point 4: calibrate with the deployment's own report error.
# At 1%, EPIC-A failed with a +1.5 dB optimistic bias and with a 5 ms (10-slot) report delay when its settings
# had been certified on clean reports. Here the calibration sessions carry the same bias or delay. Theta has 4
# settings (eta in {0.25, 1} x alpha, lam0 in {0.25, 0.5} x alpha, gamma = 0.8), 16 fresh seeds 9000-9015,
# delta = 0.05. The certified setting is then tested on seeds 0-4 under the same condition.
COND = {'bias +1.5 dB': dict(report_bias=1.5), 'delay 5 ms': dict(report_delay=10)}
a = 0.01
rows = []
for prof in ('D30', 'C300'):
    for name, kw in COND.items():
        t0 = time.time()
        df, best, ok = R.certify_sessions(GRID[prof], a, CK14, calib_seeds=range(8000, 8016), eta_mult=(0.25, 1.0),
                                          lam0_mult=(0.25, 0.5), resets=(0.8,), log=lambda *x: None, **kw)
        b = df.sort_values('worst_ucb_y').iloc[0] if not ok else df[df.worst_ucb_y <= 0].sort_values('goodput').iloc[-1]
        fr = R.runs(GRID[prof], [R._common(a, best, SAL[(prof, a)], s, **kw) for s in TEST], CK14, tag='dep')
        sm = R.summarize(fr, dict(profile=prof, condition=name), a)
        e, bt = sm[sm.policy == R.EPIC].iloc[0], sm[sm.policy != R.EPIC].sort_values('worst_bler').iloc[0]
        rows.append(dict(profile=prof, condition=name, certified=bool(ok), **best, bound_bler=b.worst_ucb_bler,
                         epic_worst=e.worst_bler, epic_ci=e.worst_ci, epic_goodput=e.goodput, epic_verdict=e.verdict,
                         best_baseline=bt.policy, baseline_worst=bt.worst_bler, baseline_goodput=bt.goodput))
        print(rows[-1], f'{time.time() - t0:.0f} s', flush=True)
dep = pd.DataFrame(rows)
dep.to_csv(f'{OUT14}/p4_calibrate_with_deployment_errors.csv', index=False)
display(dep.round(4))

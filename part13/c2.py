# Cell 13.2 (CPU, about 1 to 1.5 hours; every run is saved, so a rerun continues). Point 8: the detector
# setting as part of Theta. Theta = {(k, W) = (3, 10), (2, 10)}, each with the certified (eta, lam0, gamma)
# of Table II, certified together on FRESH seeds 6000-6015 (never used before): delta = 0.05 split over
# 2 settings x 4 speed groups. Then the setting that passes with the higher goodput is the one to use.
rows = []
for prof in ('D30', 'C300'):
    for a in (0.1, 0.01):
        c = CERT[(prof, a)]
        conf = [(c['eta'], c['robust_lam0'], c['reset_factor'])]
        for k in (3, 2):
            t0 = time.time()
            df, _, ok = R.certify_sessions(GRID[prof], a, CK13, calib_seeds=range(5000, 5016), configs=conf,
                                           delta_ltt=0.025, det_k=k, det_window=10, log=lambda *x: None)
            r = df.iloc[0]
            rows.append(dict(profile=prof, target=a, detector=f'({k},10)', passed=bool(ok), bound_bler=r.worst_ucb_bler,
                             worst_slot_bler=r.worst_slot_bler, worst_speed=r.worst_speed,
                             min_sessions=r.min_sessions, goodput=r.goodput))
            print(rows[-1], f'{time.time() - t0:.0f} s', flush=True)
det13 = pd.DataFrame(rows)
det13.to_csv(f'{OUT13}/p8_detector_certification.csv', index=False)
display(det13.round(4))

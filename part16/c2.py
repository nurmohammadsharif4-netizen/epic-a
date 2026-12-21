# Cell 16.2 (CPU, about 10 minutes). Mitigating HARQ delay at 1%: screen 7 more conservative variants of EPIC-A
# with outcomes 4 slots late (2 ms), on 2 screening seeds 16000-16001 that are used nowhere else. Each variant
# changes one or more of: start threshold lam0, burst detector k (2 of 10 NACKs instead of 3), burst cut gamma,
# plausibility level kappa (0.02 instead of 0.05: the robust score keeps fast groups plausible longer), forgetting
# rho. The best variant (worst group <= 0.0085 on both profiles, highest goodput; else the lowest worst group)
# goes to 16.3 for certification on fresh seeds.
a, D = 0.01, 4
VAR = {
    'V1 lam0 0.1a':                      dict(robust_lam0=0.001, reset_factor=0.8),
    'V2 lam0 0.25a, det 2/10':           dict(robust_lam0=0.0025, reset_factor=0.8, det_k=2),
    'V3 lam0 0.25a, kappa 0.02':         dict(robust_lam0=0.0025, reset_factor=0.8, delta=0.02),
    'V4 lam0 0.25a, gamma 0.5':          dict(robust_lam0=0.0025, reset_factor=0.5),
    'V5 det 2/10, kappa 0.02, gamma 0.5': dict(robust_lam0=0.0025, reset_factor=0.5, det_k=2, delta=0.02),
    'V6 V5 with lam0 0.1a':              dict(robust_lam0=0.001, reset_factor=0.5, det_k=2, delta=0.02),
    'V7 V5 with rho 0.95':               dict(robust_lam0=0.0025, reset_factor=0.5, det_k=2, delta=0.02, forget=0.95),
}
rows = []
for name, v in VAR.items():
    for prof in ('D30', 'C300'):
        x = [dict(alpha=a, n_users=1000, n_slots=2000, seed=s, policies=[R.EPIC], eta=0.0025, harq_delay=D, **v)
             for s in (16000, 16001)]
        sm = R.summarize(R.runs(GRID[prof], x, CK16, tag='scr'), None, a).iloc[0]
        rows.append(dict(variant=name, profile=prof, worst=sm.worst_bler, goodput=sm.goodput))
    print(name, 'done', flush=True)
scr = pd.DataFrame(rows)
scr.to_csv(f'{OUT16}/p4_mitigation_screen.csv', index=False)
w = scr.pivot(index='variant', columns='profile', values=['worst', 'goodput'])
w['max_worst'] = w['worst'].max(1); w['mean_goodput'] = w['goodput'].mean(1)
ok = w[w.max_worst <= 0.0085]
PICK = (ok.sort_values('mean_goodput').index[-1] if len(ok) else w.sort_values('max_worst').index[0])
display(w.round(4)); print('picked for certification:', PICK)

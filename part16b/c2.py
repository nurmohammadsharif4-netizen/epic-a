# Cell 16b.2 (CPU, about 5 minutes). The 16.2 screen showed that a more conservative threshold or detector
# alone leaves a floor of about 0.0105 with a 4-slot HARQ delay: the errors come in the few slots after a speed
# jump. Here EPIC-A also scores every pair for the next faster speed class (widen_up), with the paper's settings
# and with the V7 settings, on the same 2 screening seeds 16000-16001.
a, D = 0.01, 4
VAR = {
    'W1 widen, paper settings': dict(widen_up=True),
    'W2 widen, V7 settings':    dict(widen_up=True, robust_lam0=0.0025, reset_factor=0.5, det_k=2, delta=0.02, forget=0.95),
}
rows = []
for name, v in VAR.items():
    for prof in ('D30', 'C300'):
        base = dict(CERT[(prof, a)]); base.update({k: x for k, x in v.items() if k in base})
        kw = dict(base, **{k: x for k, x in v.items() if k not in base})
        x = [dict(alpha=a, n_users=1000, n_slots=2000, seed=s, policies=[R.EPIC], harq_delay=D, **kw) for s in (16000, 16001)]
        sm = R.summarize(R.runs(GRID[prof], x, CK16, tag='scr'), None, a).iloc[0]
        rows.append(dict(variant=name, profile=prof, worst=sm.worst_bler, goodput=sm.goodput))
    print(name, 'done', flush=True)
scr = pd.DataFrame(rows); scr.to_csv(f'{OUT16}/p4_widen_screen.csv', index=False)
w = scr.pivot(index='variant', columns='profile', values=['worst', 'goodput'])
w['max_worst'] = w['worst'].max(1); w['mean_goodput'] = w['goodput'].mean(1)
ok = w[w.max_worst <= 0.0085]
PICK = (ok.sort_values('mean_goodput').index[-1] if len(ok) else w.sort_values('max_worst').index[0])
display(w.round(4)); print('picked for certification:', PICK)

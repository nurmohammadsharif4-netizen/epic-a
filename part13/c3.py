# Cell 13.3 (CPU, about 1 hour). Point 7: remove-one-at-a-time ablation on the test seeds, both profiles
# and targets, with the certified settings. Each variant removes exactly one part of EPIC-A; the online
# threshold is removed by eta = 0 (the threshold stays at lam0, cut only by the burst detector).
# Point 8 test-seed check: full EPIC-A with detector (2,10) in place of (3,10).
VARS = ['EPIC-A3 + Doppler', 'EPIC-A - robust score', 'EPIC-A - burst detector', 'EPIC-A - Doppler',
        'EPIC-A - speed hint']
out = []
for prof in ('D30', 'C300'):
    for a in (0.1, 0.01):
        c = CERT[(prof, a)]
        common = dict(alpha=a, n_users=1000, n_slots=2000)
        for name, extra, pols in [('one run', {}, VARS),
                                  ('EPIC-A - online threshold', dict(eta=0.0), [R.EPIC]),
                                  ('EPIC-A, detector (2,10)', dict(det_k=2), [R.EPIC])]:
            kw = dict(c, **extra)
            fr = R.runs(GRID[prof], [dict(common, seed=s, policies=pols, **kw) for s in TEST], CK13, tag='abl')
            sm = R.summarize(fr, dict(profile=prof, target=a), a)
            if name != 'one run':
                sm['policy'] = name
            out.append(sm)
        print(prof, a, 'done', flush=True)
abl = pd.concat(out, ignore_index=True)
abl.to_csv(f'{OUT13}/p7_ablation_remove_one.csv', index=False)
show = abl[['profile', 'target', 'policy', 'worst_group', 'worst_bler', 'worst_ci', 'goodput', 'verdict']]
display(show.round(4))

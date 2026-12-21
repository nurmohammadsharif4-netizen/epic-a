# Cell 13.5 (CPU, about 1 hour). Point 13: do the results depend on the mean session length of 100 slots?
# Mean 50 and 300 slots (cap = 3 x mean), all six methods, certified settings and tuned SALAD unchanged,
# test seeds 0-2, both profiles and targets.
out = []
for ms in (50, 300):
    for prof in ('D30', 'C300'):
        for a in (0.1, 0.01):
            args = [R._common(a, CERT[(prof, a)], SAL[(prof, a)], s, mean_session=ms, max_session=3 * ms)
                    for s in range(3)]
            out.append(R.summarize(R.runs(GRID[prof], args, CK13, tag='ms'),
                                   dict(mean_session=ms, profile=prof, target=a), a))
            print('mean session', ms, prof, a, 'done', flush=True)
ms13 = pd.concat(out, ignore_index=True)
ms13.to_csv(f'{OUT13}/p13_session_length.csv', index=False)
display(ms13[['mean_session', 'profile', 'target', 'policy', 'worst_bler', 'worst_ci', 'goodput', 'verdict']].round(4))

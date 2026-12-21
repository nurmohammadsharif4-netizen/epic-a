# Cell 14.4 (CPU, about 30 minutes). Review point 1: is there a regime where the robust score matters?
# Short sessions (mean 20 or 50 slots) and a poor speed hint (wrong 50% of the time instead of 20%), where
# the posterior is still split when most decisions are made. Full EPIC-A vs EPIC-A without the robust score
# vs Posterior TS, certified settings, both profiles and targets, test seeds 0-4.
out = []
for ms, pw in [(20, 0.5), (50, 0.5), (100, 0.5)]:
    for prof in ('D30', 'C300'):
        for a in (0.1, 0.01):
            x = [dict(alpha=a, n_users=1000, n_slots=2000, seed=s, mean_session=ms, max_session=3 * ms, p_wrong=pw,
                      policies=[R.EPIC, 'EPIC-A - robust score', 'Joint Thompson sampling'], **CERT[(prof, a)]) for s in TEST]
            out.append(R.summarize(R.runs(GRID[prof], x, CK14, tag='rob'),
                                   dict(mean_session=ms, p_wrong=pw, profile=prof, target=a), a))
        print('mean session', ms, 'done', flush=True)
rob = pd.concat(out, ignore_index=True)
rob.to_csv(f'{OUT14}/p1_robust_score_regime.csv', index=False)
display(rob[['mean_session', 'p_wrong', 'profile', 'target', 'policy', 'worst_bler', 'worst_ci', 'goodput', 'verdict']].round(4))

# Cell 14.5 (a minute). A time trace for a figure: one user on TDL-C at the 10% target, in one long session,
# held at 60 km/h and forced to 350 km/h at slot 300. Records the posterior over speeds, the threshold, the
# DM-RS and MCS chosen, the outcome and the detector firing.
R.TRACE.clear()
for a in (0.1, 0.01):
    R.TRACE.clear()
    R.run(R.tables(GRID['C300']), alpha=a, n_users=50, n_slots=700, seed=11, mean_session=1e9, max_session=0,
          policies=[R.EPIC], trace_user=0, force=((0, 0, 1), (0, 300, 3)), **CERT[('C300', a)])
    tr = pd.DataFrame(R.TRACE); tr.to_csv(f'{OUT14}/trace_C300_{a}.csv', index=False)
    print(a, len(tr), 'slots; detector fired at', tr.t[tr.burst].tolist()[:10])
display(tr.iloc[290:320].round(3))

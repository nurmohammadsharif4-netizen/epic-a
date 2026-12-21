# Cell 13.6 (CPU, about 1 to 2 hours; saved per seed). Point 9: Berlin V2X replayed in real time,
# 2,000 slots per 1 s sample (the paper used 50, i.e. 40x faster). 1,000 users x 20,000 slots (10 s each,
# sessions of about 50 ms restart at random points of the test drives), seeds 0-2, certified TDL-C
# settings. Needs cellular_dataframe.parquet in EPIC-A/berlin_v2x (it is there from stage 3d).
PARQUET = f'{ROOT}/berlin_v2x/cellular_dataframe.parquet'
assert os.path.exists(PARQUET), 'cellular_dataframe.parquet not found in EPIC-A/berlin_v2x'
CKB = f'{CK13}/berlin'; os.makedirs(CKB, exist_ok=True)
rows = []
for a in (0.1, 0.01):
    t0 = time.time()
    d, mean, ci = V.run_seeds(GRID['C300'], PARQUET, seeds=range(3), cache_dir=CKB, log=lambda *x: None,
                              alpha=a, slots_per_sample=2000, n_slots=20000, **CERT[('C300', a)])
    m, c = mean.xs('all', level='group'), ci.xs('all', level='group')
    for p in m.index:
        rows.append(dict(target=a, policy=p, worst_speed_bin_bler=m.loc[p, 'worst_speed_bin_bler'],
                         ci=c.loc[p, 'worst_speed_bin_bler'], worst_area_bler=m.loc[p, 'worst_area_bler'],
                         goodput=m.loc[p, 'goodput_kbit_per_slot']))
    print('target', a, f'done in {time.time() - t0:.0f} s', flush=True)
bv13 = pd.DataFrame(rows)
bv13.to_csv(f'{OUT13}/p9_berlin_real_time.csv', index=False)
display(bv13.round(4))

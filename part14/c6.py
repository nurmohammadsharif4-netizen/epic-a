# Cell 14.6: all Part 14 tables in one printout (copy everything below and send it back)
import glob
for f in sorted(glob.glob(f'{OUT14}/*.csv')):
    if 'trace' in f:
        continue
    print('=====', os.path.basename(f)); print(pd.read_csv(f).round(4).to_csv(index=False))

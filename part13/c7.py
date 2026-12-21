# Cell 13.7: all Part 13 tables in one printout (copy everything below and send it back)
import glob
for f in sorted(glob.glob(f'{OUT13}/*.csv')):
    print('=====', os.path.basename(f)); print(pd.read_csv(f).round(4).to_csv(index=False))

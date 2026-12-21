# Cell 16b.4: all Part 16b tables in one printout (copy everything below and send it back, or screenshot it)
import glob
for f in sorted(glob.glob(f'{OUT16}/*.csv')):
    print('=====', os.path.basename(f)); print(pd.read_csv(f).round(4).to_csv(index=False))

import pandas as pd
import glob
import os

data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
all_train_files = sorted(glob.glob(os.path.join(data_dir, 'training_*.parquet')))
use_cols = ['PHASE_mvt', 'TAXITIME_SEC_mvt', 'ADEP_mvt', 'RUNWAY_mvt', 'STAND_mvt']

dfs = []
for f in all_train_files:
    df = pd.read_parquet(f, columns=use_cols)
    dfs.append(df[df['PHASE_mvt'] == 'DEP'])

train_df = pd.concat(dfs, ignore_index=True)

hist_stats = train_df.groupby(['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'])['TAXITIME_SEC_mvt'].mean().reset_index()

dupes = hist_stats[hist_stats.duplicated(['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'], keep=False)]
print("hist_stats duplicates:", len(dupes))


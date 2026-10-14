import pandas as pd
import numpy as np
import glob
import os

data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
ranking_path = os.path.join(data_dir, 'ranking.parquet')
use_cols = ['MVT_ID_mvt', 'PHASE_mvt', 'MVT_TIME_UTC_mvt', 'TAXITIME_SEC_mvt',
            'ADEP_mvt', 'ADES_mvt', 'RUNWAY_mvt', 'STAND_mvt']

dfs = []
# JUST 1 train file to check
df = pd.read_parquet(os.path.join(data_dir, 'training_2025-12-01_2026-01-01.parquet'), columns=use_cols)
df['is_train'] = 1
dfs.append(df)

df_rank = pd.read_parquet(ranking_path, columns=use_cols)
df_rank['is_train'] = 0
dfs.append(df_rank)

full_df = pd.concat(dfs, ignore_index=True)

def check(msg):
    c = len(full_df[(full_df['is_train'] == 0) & (full_df['PHASE_mvt'] == 'DEP')])
    print(f"{msg}: {c}")

check("After concat")

full_df = full_df.sort_values('MVT_TIME_UTC_mvt').reset_index(drop=True)
check("After sort")

full_df['AIRPORT_mvt'] = np.where(full_df['PHASE_mvt'] == 'DEP', full_df['ADEP_mvt'], full_df['ADES_mvt'])

full_df = full_df.set_index('MVT_TIME_UTC_mvt')
full_df['dummy'] = 1
grouped = full_df[['AIRPORT_mvt', 'dummy']].groupby('AIRPORT_mvt')
rolling_30m = grouped.rolling('30min').count()
full_df['airport_mvt_30m'] = rolling_30m['dummy'].values - 1
full_df.drop(columns=['dummy', 'AIRPORT_mvt'], inplace=True)
full_df = full_df.reset_index()

check("After rolling")

train_mask = (full_df['is_train'] == 1) & (full_df['PHASE_mvt'] == 'DEP')
hist_stats = full_df[train_mask].groupby(['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'])['TAXITIME_SEC_mvt'].agg(['mean', 'median', 'count']).reset_index()

full_df = pd.merge(full_df, hist_stats, on=['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'], how='left')
check("After merge 1")

hist_stats_rw = full_df[train_mask].groupby(['ADEP_mvt', 'RUNWAY_mvt'])['TAXITIME_SEC_mvt'].agg(['mean', 'median', 'count']).reset_index()
full_df = pd.merge(full_df, hist_stats_rw, on=['ADEP_mvt', 'RUNWAY_mvt'], how='left')
check("After merge 2")

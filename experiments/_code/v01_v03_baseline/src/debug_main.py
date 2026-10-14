import pandas as pd
data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
ranking_path = f"{data_dir}/ranking.parquet"
train_path = f"{data_dir}/training_2025-12-01_2026-01-01.parquet"

use_cols = ['MVT_ID_mvt', 'PHASE_mvt', 'MVT_TIME_UTC_mvt', 'TAXITIME_SEC_mvt',
            'ADEP_mvt', 'ADES_mvt', 'RUNWAY_mvt', 'STAND_mvt']
df_rank = pd.read_parquet(ranking_path, columns=use_cols)
df_rank['is_train'] = 0
df_train = pd.read_parquet(train_path, columns=use_cols)
df_train['is_train'] = 1

full_df = pd.concat([df_train, df_rank], ignore_index=True)
train_mask = (full_df['is_train'] == 1) & (full_df['PHASE_mvt'] == 'DEP')

hist_stats = full_df[train_mask].groupby(['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'])['TAXITIME_SEC_mvt'].agg(['mean', 'median', 'count']).reset_index()

print("hist_stats rows:", len(hist_stats))
print("hist_stats unique combinations:", len(hist_stats[['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt']].drop_duplicates()))

full_df = pd.merge(full_df, hist_stats, on=['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'], how='left')
print("full_df rows after merge 1:", len(full_df))

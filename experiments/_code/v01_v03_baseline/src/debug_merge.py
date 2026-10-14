import pandas as pd
import gc
data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
ranking_path = f"{data_dir}/ranking.parquet"
train_path = f"{data_dir}/training_2025-12-01_2026-01-01.parquet"

df_rank = pd.read_parquet(ranking_path, columns=['MVT_ID_mvt', 'PHASE_mvt', 'TAXITIME_SEC_mvt', 'ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'])
df_rank['is_train'] = 0
df_train = pd.read_parquet(train_path, columns=['MVT_ID_mvt', 'PHASE_mvt', 'TAXITIME_SEC_mvt', 'ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'])
df_train['is_train'] = 1

full_df = pd.concat([df_train, df_rank], ignore_index=True)
print("full_df len:", len(full_df))

train_mask = (full_df['is_train'] == 1) & (full_df['PHASE_mvt'] == 'DEP')
hist_stats = full_df[train_mask].groupby(['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'], dropna=False)['TAXITIME_SEC_mvt'].agg(['mean', 'count']).reset_index()

print("hist_stats rows:", len(hist_stats))
print("hist_stats unique ADEP, STAND, RUNWAY combinations:", len(hist_stats[['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt']].drop_duplicates()))

# Let's do the merge and see
merged = pd.merge(full_df, hist_stats, on=['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'], how='left')
print("merged len:", len(merged))

# What about hist_stats_rw?
hist_stats_rw = full_df[train_mask].groupby(['ADEP_mvt', 'RUNWAY_mvt'], dropna=False)['TAXITIME_SEC_mvt'].agg(['mean', 'count']).reset_index()
print("hist_stats_rw rows:", len(hist_stats_rw))
print("hist_stats_rw unique ADEP, RUNWAY combinations:", len(hist_stats_rw[['ADEP_mvt', 'RUNWAY_mvt']].drop_duplicates()))

merged2 = pd.merge(merged, hist_stats_rw, on=['ADEP_mvt', 'RUNWAY_mvt'], how='left')
print("merged2 len:", len(merged2))


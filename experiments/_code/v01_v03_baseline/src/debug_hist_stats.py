import pandas as pd
import gc
data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
import glob
import os

all_train_files = sorted(glob.glob(os.path.join(data_dir, 'training_*.parquet')))
ranking_path = os.path.join(data_dir, 'ranking.parquet')

use_cols = ['MVT_ID_mvt', 'PHASE_mvt', 'MVT_TIME_UTC_mvt', 'TAXITIME_SEC_mvt',
            'ADEP_mvt', 'ADES_mvt', 'RUNWAY_mvt', 'STAND_mvt', 'AIRCRAFT_TYPE_mvt',
            'FLIGHT_RULE_mvt', 'MARKET_SEGMENT_flt', 'AIRCRAFT_OPERATOR_flt', 'WK_TBL_CAT_flt']
            
dfs = []
for f in all_train_files[:2]:  # Just load 2 files to save time
    df = pd.read_parquet(f, columns=use_cols)
    df['is_train'] = 1
    dfs.append(df)
    
df_rank = pd.read_parquet(ranking_path, columns=use_cols)
df_rank['is_train'] = 0
dfs.append(df_rank)

full_df = pd.concat(dfs, ignore_index=True)

# MOCK WHAT WAS DONE:
# "reduce_mem_usage" might change types?
# full_df = reduce_mem_usage(full_df)

train_mask = (full_df['is_train'] == 1) & (full_df['PHASE_mvt'] == 'DEP') & (full_df['TAXITIME_SEC_mvt'].notnull()) & (full_df['TAXITIME_SEC_mvt'] > 0) & (full_df['TAXITIME_SEC_mvt'] < 7200)

hist_stats = full_df[train_mask].groupby(['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'])['TAXITIME_SEC_mvt'].agg(['mean', 'median', 'count']).reset_index()

print("hist_stats unique combinations:", len(hist_stats[['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt']].drop_duplicates()))
print("hist_stats rows:", len(hist_stats))

hist_stats_rw = full_df[train_mask].groupby(['ADEP_mvt', 'RUNWAY_mvt'])['TAXITIME_SEC_mvt'].agg(['mean', 'median', 'count']).reset_index()
print("hist_stats_rw unique combinations:", len(hist_stats_rw[['ADEP_mvt', 'RUNWAY_mvt']].drop_duplicates()))
print("hist_stats_rw rows:", len(hist_stats_rw))

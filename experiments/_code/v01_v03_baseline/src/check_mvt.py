import pandas as pd
df_ranking = pd.read_parquet("<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/ranking.parquet")
df_dep = df_ranking[df_ranking['PHASE_mvt'] == 'DEP']
print("MVT_TIME_UTC_mvt nulls in DEP:", df_dep['MVT_TIME_UTC_mvt'].isnull().sum())
print("BLOCK_TIME_UTC_mvt nulls in DEP:", df_dep['BLOCK_TIME_UTC_mvt'].isnull().sum())

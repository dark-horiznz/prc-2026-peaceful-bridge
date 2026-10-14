import pandas as pd
data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
ranking_path = f"{data_dir}/ranking.parquet"
df_rank = pd.read_parquet(ranking_path)
print("Original ranking rows:", len(df_rank))
print("Original ranking DEP rows:", len(df_rank[df_rank['PHASE_mvt'] == 'DEP']))
print("Unique MVT_ID_mvt in ranking:", df_rank['MVT_ID_mvt'].nunique())

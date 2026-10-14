import pandas as pd
data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
ranking_path = f"{data_dir}/ranking.parquet"
df_rank = pd.read_parquet(ranking_path)
print("DEP rows:", len(df_rank[df_rank['PHASE_mvt'] == 'DEP']))
print("Unique DEP MVT_ID_mvt:", df_rank[df_rank['PHASE_mvt'] == 'DEP']['MVT_ID_mvt'].nunique())
dupes = df_rank[df_rank['PHASE_mvt'] == 'DEP']
print("Dupes count:", len(dupes[dupes.duplicated('MVT_ID_mvt')]))

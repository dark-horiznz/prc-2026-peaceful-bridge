import pandas as pd
data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
ranking_path = f"{data_dir}/ranking.parquet"
df_rank = pd.read_parquet(ranking_path)
print("Original df_rank DEP MVT_ID_mvt unique:", df_rank[df_rank['PHASE_mvt']=='DEP']['MVT_ID_mvt'].nunique())

# check how many test_df got created
test_df = pd.read_parquet('<home>/Documents/ChatGPT/PRC-Challenge/solution/submissions/peaceful-bridge_v2/peaceful-bridge_v2.parquet')
print("test_df rows:", len(test_df))

df_sub = pd.read_parquet(f"{data_dir}/submitting.parquet")
print("df_sub rows:", len(df_sub))

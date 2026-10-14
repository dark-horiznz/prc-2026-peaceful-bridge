import pandas as pd
df_training = pd.read_parquet("<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/training_2025-12-01_2026-01-01.parquet")
df_ranking = pd.read_parquet("<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/ranking.parquet")
print("Training dates:")
print(df_training['MVT_TIME_UTC_mvt'].min(), df_training['MVT_TIME_UTC_mvt'].max())
print("Ranking dates:")
print(df_ranking['MVT_TIME_UTC_mvt'].min(), df_ranking['MVT_TIME_UTC_mvt'].max())

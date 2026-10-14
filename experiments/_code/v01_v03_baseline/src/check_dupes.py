import pandas as pd
df = pd.read_parquet('<home>/Documents/ChatGPT/PRC-Challenge/solution/submissions/peaceful-bridge_v2/peaceful-bridge_v2.parquet')
print("Total rows:", len(df))
print("Unique MVT_ID_mvt:", df['MVT_ID_mvt'].nunique())
dupes = df[df.duplicated('MVT_ID_mvt', keep=False)]
print("Duplicates:")
print(dupes.head())

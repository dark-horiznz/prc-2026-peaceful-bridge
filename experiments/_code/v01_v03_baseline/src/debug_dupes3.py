import pandas as pd
df = pd.read_parquet('<home>/Documents/ChatGPT/PRC-Challenge/solution/submissions/peaceful-bridge_v2/peaceful-bridge_v2.parquet')
dupes = df[df.duplicated('MVT_ID_mvt', keep=False)]
print("Dupe IDs:")
print(dupes['MVT_ID_mvt'].value_counts().head(5))

# Let's read ranking.parquet and see if these IDs are duplicated there? We already checked, it's not.

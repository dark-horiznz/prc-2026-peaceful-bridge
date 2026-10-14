import pandas as pd
import numpy as np

# Load ranking dataset
ranking_path = "<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/ranking.parquet"
print("Loading ranking data...")
df_ranking = pd.read_parquet(ranking_path)

# Load a sample training dataset (e.g., Dec 2025)
training_path = "<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/training_2025-12-01_2026-01-01.parquet"
print(f"Loading training data from {training_path}...")
df_training = pd.read_parquet(training_path)

print("\n--- Columns in ranking dataset ---")
print(df_ranking.columns.tolist())

# Target columns for time gaps investigation
time_cols = [c for c in df_ranking.columns if 'OBT' in c or 'TIME' in c]
print(f"\nTime-related columns to investigate: {time_cols}")

print("\n--- Null % in Training vs Ranking ---")
comparison = []
for col in df_ranking.columns:
    train_null = df_training[col].isnull().mean() * 100
    rank_null = df_ranking[col].isnull().mean() * 100
    if abs(train_null - rank_null) > 5 or train_null > 0 or rank_null > 0:
        comparison.append({
            'Feature': col,
            'Train_Null_%': train_null,
            'Rank_Null_%': rank_null,
            'Diff_%': rank_null - train_null
        })

if comparison:
    df_comp = pd.DataFrame(comparison).sort_values(by='Diff_%', ascending=False)
    print(df_comp.to_string(index=False))
else:
    print("No significant differences in null distributions.")
    
# Let's also check time gap distributions if possible
# Wait, let's just run this first to understand the nulls.

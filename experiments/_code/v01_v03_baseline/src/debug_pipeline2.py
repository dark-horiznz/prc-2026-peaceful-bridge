import pandas as pd
import numpy as np
import glob
import os

data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
ranking_path = os.path.join(data_dir, 'ranking.parquet')

# JUST READ RANKING
full_df = pd.read_parquet(ranking_path, columns=['MVT_ID_mvt', 'PHASE_mvt'])

print("Ranking rows:", len(full_df))
print("Ranking ID count for 202500672.0:", len(full_df[full_df['MVT_ID_mvt'] == 202500672.0]))


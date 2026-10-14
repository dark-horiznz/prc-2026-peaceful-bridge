import pandas as pd
df_training = pd.read_parquet("<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/training_2025-12-01_2026-01-01.parquet")
df_ranking = pd.read_parquet("<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/ranking.parquet")
for df in [df_training, df_ranking]:
    df_dep = df[df['PHASE_mvt'] == 'DEP'].copy()
    df_dep['diff_AOBT'] = (df_dep['MVT_TIME_UTC_mvt'] - df_dep['AOBT_3_flt']).dt.total_seconds()
    df_dep['diff_EOBT'] = (df_dep['MVT_TIME_UTC_mvt'] - df_dep['EOBT_1_flt']).dt.total_seconds()
    df_dep['diff_SCHED'] = (df_dep['MVT_TIME_UTC_mvt'] - df_dep['SCHED_TIME_UTC_mvt']).dt.total_seconds()
    print("--- Dataset ---")
    print("diff_AOBT stats:\n", df_dep['diff_AOBT'].describe())
    print("diff_EOBT stats:\n", df_dep['diff_EOBT'].describe())
    print("diff_SCHED stats:\n", df_dep['diff_SCHED'].describe())

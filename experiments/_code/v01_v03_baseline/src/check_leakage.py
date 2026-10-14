import pandas as pd
df_training = pd.read_parquet("<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/training_2025-12-01_2026-01-01.parquet")
df_dep = df_training[df_training['PHASE_mvt'] == 'DEP'].copy()
df_dep['diff_AOBT'] = (df_dep['MVT_TIME_UTC_mvt'] - df_dep['AOBT_3_flt']).dt.total_seconds()
df_dep['diff_EOBT'] = (df_dep['MVT_TIME_UTC_mvt'] - df_dep['EOBT_1_flt']).dt.total_seconds()
df_dep['diff_LOBT'] = (df_dep['MVT_TIME_UTC_mvt'] - df_dep['LOBT_flt']).dt.total_seconds()

print("Correlation with TAXITIME_SEC_mvt:")
print("diff_AOBT:", df_dep['diff_AOBT'].corr(df_dep['TAXITIME_SEC_mvt']))
print("diff_EOBT:", df_dep['diff_EOBT'].corr(df_dep['TAXITIME_SEC_mvt']))
print("diff_LOBT:", df_dep['diff_LOBT'].corr(df_dep['TAXITIME_SEC_mvt']))

import pandas as pd
import numpy as np

def main():
    train_path = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/training_2025-01-01_2025-02-01.parquet'
    df_train = pd.read_parquet(train_path)
    df_dep = df_train[df_train['PHASE_mvt'] == 'DEP'].copy()
    
    # Calculate taxi time based on AOBT_3_flt
    if 'AOBT_3_flt' in df_dep.columns:
        aobt_taxi = (df_dep['MVT_TIME_UTC_mvt'] - df_dep['AOBT_3_flt']).dt.total_seconds()
        
        mask = df_dep['AOBT_3_flt'].notnull()
        mae = np.mean(np.abs(aobt_taxi[mask] - df_dep.loc[mask, 'TAXITIME_SEC_mvt']))
        print(f"MAE using AOBT_3_flt: {mae}")
        
    if 'EOBT_1_flt' in df_dep.columns:
        eobt_taxi = (df_dep['MVT_TIME_UTC_mvt'] - df_dep['EOBT_1_flt']).dt.total_seconds()
        mask = df_dep['EOBT_1_flt'].notnull()
        mae_eobt = np.mean(np.abs(eobt_taxi[mask] - df_dep.loc[mask, 'TAXITIME_SEC_mvt']))
        print(f"MAE using EOBT_1_flt: {mae_eobt}")

    if 'LOBT_flt' in df_dep.columns:
        lobt_taxi = (df_dep['MVT_TIME_UTC_mvt'] - df_dep['LOBT_flt']).dt.total_seconds()
        mask = df_dep['LOBT_flt'].notnull()
        mae_lobt = np.mean(np.abs(lobt_taxi[mask] - df_dep.loc[mask, 'TAXITIME_SEC_mvt']))
        print(f"MAE using LOBT_flt: {mae_lobt}")

    # Let's also print 5 rows to see visually
    cols = ['TAXITIME_SEC_mvt', 'BLOCK_TIME_UTC_mvt', 'MVT_TIME_UTC_mvt', 'AOBT_3_flt', 'EOBT_1_flt', 'LOBT_flt']
    print(df_dep[cols].head(10))

if __name__ == '__main__':
    main()

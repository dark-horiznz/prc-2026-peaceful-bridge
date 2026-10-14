import pandas as pd
import numpy as np

def main():
    train_path = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets/training_2025-01-01_2025-02-01.parquet'
    df_train = pd.read_parquet(train_path)
    
    # Filter for departures
    df_dep = df_train[df_train['PHASE_mvt'] == 'DEP'].copy()
    print(f"Number of departures in Jan 2025: {len(df_dep)}")
    
    print("\nValue counts for ADEP_mvt:")
    print(df_dep['ADEP_mvt'].value_counts())
    
    print("\nValue counts for RUNWAY_mvt:")
    print(df_dep['RUNWAY_mvt'].value_counts().head(20))
    
    # Missing values in departures
    print("\nMissing values in departures:")
    print(df_dep.isnull().sum()[df_dep.isnull().sum() > 0])
    
    # Target variable stats
    print("\nTarget TAXITIME_SEC_mvt stats:")
    print(df_dep['TAXITIME_SEC_mvt'].describe())

if __name__ == '__main__':
    main()

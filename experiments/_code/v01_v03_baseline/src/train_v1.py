import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import root_mean_squared_error
import glob
import os

def load_data(file_paths):
    dfs = []
    for f in file_paths:
        df = pd.read_parquet(f)
        # We only care about departures
        df = df[df['PHASE_mvt'] == 'DEP'].copy()
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

def feature_engineering(df):
    # Time differences
    if 'AOBT_3_flt' in df.columns:
        df['diff_AOBT'] = (df['MVT_TIME_UTC_mvt'] - df['AOBT_3_flt']).dt.total_seconds()
    if 'EOBT_1_flt' in df.columns:
        df['diff_EOBT'] = (df['MVT_TIME_UTC_mvt'] - df['EOBT_1_flt']).dt.total_seconds()
    if 'LOBT_flt' in df.columns:
        df['diff_LOBT'] = (df['MVT_TIME_UTC_mvt'] - df['LOBT_flt']).dt.total_seconds()
    if 'IOBT_flt' in df.columns:
        df['diff_IOBT'] = (df['MVT_TIME_UTC_mvt'] - df['IOBT_flt']).dt.total_seconds()
    if 'SCHED_TIME_UTC_mvt' in df.columns:
        df['diff_SCHED'] = (df['MVT_TIME_UTC_mvt'] - df['SCHED_TIME_UTC_mvt']).dt.total_seconds()
        
    # Datetime features
    df['hour'] = df['MVT_TIME_UTC_mvt'].dt.hour
    df['minute'] = df['MVT_TIME_UTC_mvt'].dt.minute
    df['dayofweek'] = df['MVT_TIME_UTC_mvt'].dt.dayofweek
    df['month'] = df['MVT_TIME_UTC_mvt'].dt.month
    
    cat_cols = ['ADEP_mvt', 'RUNWAY_mvt', 'STAND_mvt', 'AIRCRAFT_TYPE_mvt', 
                'FLIGHT_RULE_mvt', 'MARKET_SEGMENT_flt', 'AIRCRAFT_OPERATOR_flt', 'WK_TBL_CAT_flt']
    
    for col in cat_cols:
        df[col] = df[col].astype('category')
        
    features = ['diff_AOBT', 'diff_EOBT', 'diff_LOBT', 'diff_IOBT', 'diff_SCHED', 
                'hour', 'minute', 'dayofweek', 'month'] + cat_cols
    
    return df, features

def main():
    data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
    all_train_files = sorted(glob.glob(os.path.join(data_dir, 'training_*.parquet')))
    
    # Train on first 9 months, validate on 10th (Oct) for quick prototype
    train_files = all_train_files[:9]
    valid_files = [all_train_files[9]]
    
    print("Loading train data...")
    df_train = load_data(train_files)
    print("Loading valid data...")
    df_valid = load_data(valid_files)
    
    print("Feature engineering...")
    df_train, features = feature_engineering(df_train)
    df_valid, _ = feature_engineering(df_valid)
    
    # Remove outliers for training
    df_train = df_train[(df_train['TAXITIME_SEC_mvt'] > 0) & (df_train['TAXITIME_SEC_mvt'] < 7200)].copy()
    # For validation, we keep all to reflect true RMSE
    df_valid = df_valid[df_valid['TAXITIME_SEC_mvt'].notnull()].copy()
    
    X_train = df_train[features]
    y_train = df_train['TAXITIME_SEC_mvt']
    X_valid = df_valid[features]
    y_valid = df_valid['TAXITIME_SEC_mvt']
    
    print("Training LightGBM model...")
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,
        'num_leaves': 63,
        'max_depth': 8,
        'verbose': -1,
        'n_estimators': 1000
    }
    
    model = lgb.LGBMRegressor(**params)
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
    )
    
    preds = model.predict(X_valid)
    rmse = root_mean_squared_error(y_valid, preds)
    print(f"\nValidation RMSE: {rmse:.4f}")
    
    # Feature importance
    imp = pd.DataFrame({'feature': features, 'importance': model.feature_importances_})
    print("\nFeature Importances:")
    print(imp.sort_values(by='importance', ascending=False).head(10))

if __name__ == '__main__':
    main()

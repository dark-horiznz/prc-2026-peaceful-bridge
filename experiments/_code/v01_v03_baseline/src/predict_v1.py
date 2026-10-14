import pandas as pd
import numpy as np
import lightgbm as lgb
import glob
import os

def feature_engineering(df):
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
    
    # 1. Load Training Data (all 12 months)
    print("Loading all training data...")
    all_train_files = sorted(glob.glob(os.path.join(data_dir, 'training_*.parquet')))
    dfs = []
    for f in all_train_files:
        df = pd.read_parquet(f)
        df = df[df['PHASE_mvt'] == 'DEP'].copy()
        dfs.append(df)
    df_train = pd.concat(dfs, ignore_index=True)
    
    print("Feature engineering on training data...")
    df_train, features = feature_engineering(df_train)
    
    # Remove outliers for training
    df_train = df_train[(df_train['TAXITIME_SEC_mvt'] > 0) & (df_train['TAXITIME_SEC_mvt'] < 7200)].copy()
    
    X_train = df_train[features]
    y_train = df_train['TAXITIME_SEC_mvt']
    
    # Train full model
    print("Training final LightGBM model on all data...")
    # Best params from v1 run (using fixed number of iterations like 500 or 1000)
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,
        'num_leaves': 63,
        'max_depth': 8,
        'verbose': -1,
        'n_estimators': 800
    }
    
    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train)
    
    # 2. Load Ranking Data
    print("Loading ranking data...")
    ranking_path = os.path.join(data_dir, 'ranking.parquet')
    df_rank = pd.read_parquet(ranking_path)
    
    # Only predict for departures
    df_rank_dep = df_rank[df_rank['PHASE_mvt'] == 'DEP'].copy()
    
    print("Feature engineering on ranking data...")
    df_rank_dep, _ = feature_engineering(df_rank_dep)
    
    X_test = df_rank_dep[features]
    
    print("Predicting...")
    preds = model.predict(X_test)
    
    # Handle negative predictions just in case
    preds = np.clip(preds, 0, None)
    
    df_rank_dep['TAXITIME_SEC_mvt'] = preds
    
    # 3. Create Submission
    print("Formatting submission...")
    submitting_path = os.path.join(data_dir, 'submitting.parquet')
    df_sub = pd.read_parquet(submitting_path)
    
    # Drop empty target from submitting
    df_sub = df_sub[['MVT_ID_mvt']]
    
    # Merge predictions
    pred_df = df_rank_dep[['MVT_ID_mvt', 'TAXITIME_SEC_mvt']]
    df_sub = pd.merge(df_sub, pred_df, on='MVT_ID_mvt', how='left')
    
    output_path = '<home>/Documents/ChatGPT/PRC-Challenge/solution/submissions/v1/submitting.parquet'
    df_sub.to_parquet(output_path, index=False)
    print(f"Submission saved to {output_path}")

if __name__ == '__main__':
    main()

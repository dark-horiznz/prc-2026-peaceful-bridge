import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
import glob
import os
import gc

def reduce_mem_usage(df):
    """Iterate through all the columns of a dataframe and modify the data type
    to reduce memory usage."""
    for col in df.columns:
        if col == 'MVT_ID_mvt':
            continue
        col_type = df[col].dtype
        if col_type != object and not pd.api.types.is_datetime64_any_dtype(col_type):
            c_min = df[col].min()
            c_max = df[col].max()
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)  
            elif str(col_type)[:5] == 'float':
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
    return df

def feature_engineering(df):
    # Datetime features
    df['hour'] = df['MVT_TIME_UTC_mvt'].dt.hour
    df['minute'] = df['MVT_TIME_UTC_mvt'].dt.minute
    df['dayofweek'] = df['MVT_TIME_UTC_mvt'].dt.dayofweek
    df['month'] = df['MVT_TIME_UTC_mvt'].dt.month
    
    # Categoricals
    cat_cols = ['ADEP_mvt', 'RUNWAY_mvt', 'STAND_mvt', 'AIRCRAFT_TYPE_mvt', 
                'FLIGHT_RULE_mvt', 'MARKET_SEGMENT_flt', 'AIRCRAFT_OPERATOR_flt', 'WK_TBL_CAT_flt']
    
    for col in cat_cols:
        df[col] = df[col].astype('category')
        
    features = ['hour', 'minute', 'dayofweek', 'month'] + cat_cols
    return df, features

def main():
    data_dir = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
    
    print("Loading all datasets...")
    all_train_files = sorted(glob.glob(os.path.join(data_dir, 'training_*.parquet')))
    ranking_path = os.path.join(data_dir, 'ranking.parquet')
    
    # We only need specific columns to save memory
    use_cols = ['MVT_ID_mvt', 'PHASE_mvt', 'MVT_TIME_UTC_mvt', 'TAXITIME_SEC_mvt',
                'ADEP_mvt', 'ADES_mvt', 'RUNWAY_mvt', 'STAND_mvt', 'AIRCRAFT_TYPE_mvt',
                'FLIGHT_RULE_mvt', 'MARKET_SEGMENT_flt', 'AIRCRAFT_OPERATOR_flt', 'WK_TBL_CAT_flt']
                
    dfs = []
    # Load train files
    for f in all_train_files:
        df = pd.read_parquet(f, columns=use_cols)
        df['is_train'] = 1
        dfs.append(df)
        
    # Load ranking file
    df_rank = pd.read_parquet(ranking_path, columns=use_cols)
    df_rank['is_train'] = 0
    dfs.append(df_rank)
    
    full_df = pd.concat(dfs, ignore_index=True)
    del dfs, df, df_rank
    gc.collect()
    
    full_df = reduce_mem_usage(full_df)
    
    print("Computing airport congestion features...")
    # Sort by time for rolling
    full_df = full_df.sort_values('MVT_TIME_UTC_mvt').reset_index(drop=True)
    
    # Create unified airport column (ADEP for departures, ADES for arrivals)
    full_df['AIRPORT_mvt'] = np.where(full_df['PHASE_mvt'] == 'DEP', full_df['ADEP_mvt'], full_df['ADES_mvt'])
    
    # We want to count the number of movements at the same airport in the last 30 and 60 mins.
    # Group by airport and use rolling window on the time index
    full_df = full_df.set_index('MVT_TIME_UTC_mvt')
    
    # Rolling counts per airport
    print(" - Computing rolling 30m and 60m...")
    # Using groupby.rolling.count() on a dummy column
    full_df['dummy'] = 1
    
    # Group by airport. Sort index is already maintained per group.
    # We must reset index to group, or just groupby airport and resample.
    # Pandas rolling on datetime index requires sorting, which we have.
    grouped = full_df[['AIRPORT_mvt', 'dummy']].groupby('AIRPORT_mvt')
    
    rolling_30m = grouped.rolling('30min').count()
    rolling_60m = grouped.rolling('60min').count()
    
    full_df['airport_mvt_30m'] = rolling_30m['dummy'].values - 1 # exclude self
    full_df['airport_mvt_60m'] = rolling_60m['dummy'].values - 1
    
    full_df.drop(columns=['dummy', 'AIRPORT_mvt'], inplace=True)
    full_df = full_df.reset_index()
    
    print("Computing historical averages...")
    # Compute historical average TAXITIME for (ADEP, RUNWAY, STAND) from training data ONLY
    train_mask = (full_df['is_train'] == 1) & (full_df['PHASE_mvt'] == 'DEP') & (full_df['TAXITIME_SEC_mvt'].notnull()) & (full_df['TAXITIME_SEC_mvt'] > 0) & (full_df['TAXITIME_SEC_mvt'] < 7200)
    
    hist_stats = full_df[train_mask].groupby(['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'])['TAXITIME_SEC_mvt'].agg(['mean', 'median', 'count']).reset_index()
    hist_stats.rename(columns={'mean': 'hist_taxi_mean', 'median': 'hist_taxi_median', 'count': 'hist_taxi_count'}, inplace=True)
    
    # Also create a fallback grouped by just ADEP and RUNWAY
    hist_stats_rw = full_df[train_mask].groupby(['ADEP_mvt', 'RUNWAY_mvt'])['TAXITIME_SEC_mvt'].agg(['mean', 'median', 'count']).reset_index()
    hist_stats_rw.rename(columns={'mean': 'hist_rw_taxi_mean', 'median': 'hist_rw_taxi_median', 'count': 'hist_rw_taxi_count'}, inplace=True)

    print("Merging historical averages...")
    full_df = pd.merge(full_df, hist_stats, on=['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'], how='left')
    full_df = pd.merge(full_df, hist_stats_rw, on=['ADEP_mvt', 'RUNWAY_mvt'], how='left')
    
    # Fill missing values
    full_df['hist_taxi_count'] = full_df['hist_taxi_count'].fillna(0)
    full_df['hist_rw_taxi_count'] = full_df['hist_rw_taxi_count'].fillna(0)
    
    global_mean = full_df[train_mask]['TAXITIME_SEC_mvt'].mean()
    full_df['hist_taxi_mean'] = full_df['hist_taxi_mean'].fillna(full_df['hist_rw_taxi_mean']).fillna(global_mean)
    full_df['hist_taxi_median'] = full_df['hist_taxi_median'].fillna(full_df['hist_rw_taxi_median']).fillna(global_mean)
    
    print("Base feature engineering...")
    full_df, base_features = feature_engineering(full_df)
    
    features = base_features + ['airport_mvt_30m', 'airport_mvt_60m', 
                                'hist_taxi_mean', 'hist_taxi_median', 'hist_taxi_count']
                                
    # Prepare datasets for training and testing
    print("Preparing training and test datasets...")
    # We only predict for departures
    train_df = full_df[(full_df['is_train'] == 1) & (full_df['PHASE_mvt'] == 'DEP')].copy()
    test_df = full_df[(full_df['is_train'] == 0) & (full_df['PHASE_mvt'] == 'DEP')].copy()
    
    # Outlier removal on training
    train_df = train_df[(train_df['TAXITIME_SEC_mvt'] > 0) & (train_df['TAXITIME_SEC_mvt'] < 7200)]
    
    # Sort by time for TimeSeriesSplit
    train_df = train_df.sort_values('MVT_TIME_UTC_mvt').reset_index(drop=True)
    
    X_train_full = train_df[features]
    y_train_full = train_df['TAXITIME_SEC_mvt']
    
    print("Cross-validating with TimeSeriesSplit...")
    tscv = TimeSeriesSplit(n_splits=3) # using 3 splits to save time
    
    cv_scores = []
    best_iters = []
    
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'learning_rate': 0.05,
        'num_leaves': 63,
        'max_depth': 8,
        'verbose': -1,
        'n_estimators': 1500
    }
    
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train_full)):
        print(f"Fold {fold+1}")
        X_tr, y_tr = X_train_full.iloc[train_idx], y_train_full.iloc[train_idx]
        X_va, y_va = X_train_full.iloc[val_idx], y_train_full.iloc[val_idx]
        
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        
        preds = model.predict(X_va)
        rmse = root_mean_squared_error(y_va, preds)
        cv_scores.append(rmse)
        best_iters.append(model.best_iteration_)
        print(f"  RMSE: {rmse:.4f} (Best Iteration: {model.best_iteration_})")
        
    print(f"Average CV RMSE: {np.mean(cv_scores):.4f}")
    
    avg_best_iter = int(np.mean(best_iters))
    print(f"Training final model with {avg_best_iter} iterations...")
    
    params['n_estimators'] = avg_best_iter
    final_model = lgb.LGBMRegressor(**params)
    final_model.fit(X_train_full, y_train_full)
    
    print("Feature Importances:")
    imp = pd.DataFrame({'feature': features, 'importance': final_model.feature_importances_})
    print(imp.sort_values(by='importance', ascending=False).head(15))
    
    print("Predicting on ranking data...")
    X_test = test_df[features]
    test_preds = final_model.predict(X_test)
    test_preds = np.clip(test_preds, 0, None)
    
    test_df['TAXITIME_SEC_mvt'] = test_preds
    
    print("Formatting submission...")
    sub_path = os.path.join(data_dir, 'submitting.parquet')
    df_sub = pd.read_parquet(sub_path)[['MVT_ID_mvt']]
    
    pred_df = test_df[['MVT_ID_mvt', 'TAXITIME_SEC_mvt']]
    df_sub = pd.merge(df_sub, pred_df, on='MVT_ID_mvt', how='left')
    
    out_dir = '<home>/Documents/ChatGPT/PRC-Challenge/solution/submissions/peaceful-bridge_v3'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'peaceful-bridge_v3.parquet')
    df_sub.to_parquet(out_path, index=False)
    
    print(f"Submission successfully saved to {out_path}")

if __name__ == '__main__':
    main()

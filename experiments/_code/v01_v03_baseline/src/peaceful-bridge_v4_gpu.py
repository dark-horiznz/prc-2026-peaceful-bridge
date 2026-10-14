"""
PRC Data Challenge 2026 - V4 Approach
=====================================
Taxi-out time prediction for 11 European airports.

Key improvements over V1 and V3:
- Re-includes time-diff features (EOBT, LOBT, IOBT, SCHED, AOBT) with null-safe handling
- Expanded congestion features (dep/arr-specific, runway-level, 15/30/60 min windows)
- Richer historical target encoding (airport+stand+runway, airport+actype, airport+operator)
- Cyclical time encoding, interaction features, delay indicators
- 3-model ensemble: LightGBM + XGBoost + CatBoost
- Optuna hyperparameter tuning per model
- 5-fold TimeSeriesSplit cross-validation
"""

import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
import optuna
import glob
import os
import gc
import warnings
import time

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR = '<home>/Documents/ChatGPT/PRC-Challenge/prc-2026-datasets'
OUT_DIR = '<home>/Documents/ChatGPT/PRC-Challenge/solution/submissions/peaceful-bridge_v4'
N_CV_FOLDS = 5
OPTUNA_TRIALS = 40  # per model
SEED = 42

# ─── Columns to load ───────────────────────────────────────────────────────
USE_COLS = [
    'MVT_ID_mvt', 'PHASE_mvt', 'MVT_TIME_UTC_mvt', 'BLOCK_TIME_UTC_mvt',
    'SCHED_TIME_UTC_mvt', 'TAXITIME_SEC_mvt',
    'ADEP_mvt', 'ADES_mvt', 'RUNWAY_mvt', 'STAND_mvt',
    'AIRCRAFT_TYPE_mvt', 'FLIGHT_RULE_mvt',
    'MARKET_SEGMENT_flt', 'AIRCRAFT_OPERATOR_flt', 'WK_TBL_CAT_flt',
    'FLIGHT_TYPE_flt',
    'EOBT_1_flt', 'LOBT_flt', 'IOBT_flt', 'AOBT_3_flt',
]

CAT_COLS = [
    'ADEP_mvt', 'RUNWAY_mvt', 'STAND_mvt', 'AIRCRAFT_TYPE_mvt',
    'FLIGHT_RULE_mvt', 'MARKET_SEGMENT_flt', 'AIRCRAFT_OPERATOR_flt',
    'WK_TBL_CAT_flt', 'FLIGHT_TYPE_flt',
]


def reduce_mem_usage(df):
    """Downcast numeric columns to reduce memory."""
    for col in df.columns:
        if col == 'MVT_ID_mvt':
            continue
        col_type = df[col].dtype
        if col_type != object and not pd.api.types.is_datetime64_any_dtype(col_type) \
                and str(col_type) != 'category':
            c_min, c_max = df[col].min(), df[col].max()
            if str(col_type).startswith('int'):
                for dt in [np.int8, np.int16, np.int32, np.int64]:
                    if c_min > np.iinfo(dt).min and c_max < np.iinfo(dt).max:
                        df[col] = df[col].astype(dt)
                        break
            elif str(col_type).startswith('float'):
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

def load_all_data():
    """Load training + ranking data, tag source, and combine."""
    print("=" * 60)
    print("STEP 1: Loading data")
    print("=" * 60)

    all_train_files = sorted(glob.glob(os.path.join(DATA_DIR, 'training_*.parquet')))
    ranking_path = os.path.join(DATA_DIR, 'ranking.parquet')

    dfs = []
    for f in all_train_files:
        df = pd.read_parquet(f, columns=USE_COLS)
        df['is_train'] = 1
        dfs.append(df)
        print(f"  Loaded {os.path.basename(f)}: {len(df):,} rows")

    df_rank = pd.read_parquet(ranking_path, columns=USE_COLS)
    df_rank['is_train'] = 0
    dfs.append(df_rank)
    print(f"  Loaded ranking.parquet: {len(df_rank):,} rows")

    full_df = pd.concat(dfs, ignore_index=True)
    del dfs
    gc.collect()

    full_df = reduce_mem_usage(full_df)
    print(f"  Combined dataset: {len(full_df):,} rows, {full_df.shape[1]} columns")
    return full_df


# ═══════════════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════

def _rolling_count(times_i64, window_ns):
    """Vectorized rolling count using searchsorted. O(n log n)."""
    left_bounds = times_i64 - window_ns
    left_idx = np.searchsorted(times_i64, left_bounds, side='left')
    counts = np.arange(len(times_i64)) - left_idx  # excludes self
    return counts.astype(np.float32)


def _rolling_sum_mask(times_i64, mask, window_ns, exclude_self=False):
    """Vectorized rolling sum of a boolean mask using searchsorted + cumsum."""
    cumsum = np.cumsum(mask.astype(np.float32))
    cumsum_padded = np.concatenate([[0], cumsum])
    left_bounds = times_i64 - window_ns
    left_idx = np.searchsorted(times_i64, left_bounds, side='left')
    counts = cumsum_padded[np.arange(len(times_i64)) + 1] - cumsum_padded[left_idx]
    if exclude_self:
        counts -= mask.astype(np.float32)
        counts = np.maximum(counts, 0)
    return counts.astype(np.float32)


def compute_congestion_features(full_df):
    """Compute rolling movement counts per airport and runway using vectorized searchsorted."""
    print("\n" + "=" * 60)
    print("STEP 2a: Computing congestion features")
    print("=" * 60)

    full_df = full_df.sort_values('MVT_TIME_UTC_mvt').reset_index(drop=True)

    # Unified airport column (fill NaN to avoid issues)
    full_df['AIRPORT_mvt'] = np.where(
        full_df['PHASE_mvt'] == 'DEP',
        full_df['ADEP_mvt'].fillna('UNK'),
        full_df['ADES_mvt'].fillna('UNK')
    )

    ts_i64 = full_df['MVT_TIME_UTC_mvt'].values.astype(np.int64)
    is_dep = (full_df['PHASE_mvt'] == 'DEP').values
    is_arr = (full_df['PHASE_mvt'] == 'ARR').values

    # Initialize output columns
    for col in ['total_mvt_15m', 'total_mvt_30m', 'total_mvt_60m',
                'dep_count_15m', 'dep_count_30m', 'dep_count_60m',
                'arr_count_30m', 'arr_count_60m', 'runway_dep_30m']:
        full_df[col] = np.float32(0)

    windows = {
        '15m': np.timedelta64(15, 'm').astype(np.int64),
        '30m': np.timedelta64(30, 'm').astype(np.int64),
        '60m': np.timedelta64(60, 'm').astype(np.int64),
    }

    # Process per airport
    airports = full_df['AIRPORT_mvt'].unique()
    print(f"  Processing {len(airports)} airports...")
    for airport in airports:
        mask = (full_df['AIRPORT_mvt'] == airport).values
        idx = np.where(mask)[0]
        times = ts_i64[idx]
        deps = is_dep[idx]
        arrs = is_arr[idx]

        for suffix in ['15m', '30m', '60m']:
            w = windows[suffix]
            # Total movements
            full_df.loc[full_df.index[idx], f'total_mvt_{suffix}'] = _rolling_count(times, w)
            # Departure counts
            full_df.loc[full_df.index[idx], f'dep_count_{suffix}'] = _rolling_sum_mask(
                times, deps, w, exclude_self=True
            )

        for suffix in ['30m', '60m']:
            w = windows[suffix]
            full_df.loc[full_df.index[idx], f'arr_count_{suffix}'] = _rolling_sum_mask(
                times, arrs, w, exclude_self=False
            )

    # Runway-level departure counts (30 min)
    print("  Computing runway-level departure counts...")
    full_df['ADEP_RWY'] = (
        full_df['ADEP_mvt'].fillna('UNK').astype(str) + '_' +
        full_df['RUNWAY_mvt'].fillna('UNK').astype(str)
    )
    dep_df = full_df[is_dep]
    rwy_groups = dep_df.groupby('ADEP_RWY')
    w30 = windows['30m']

    for rwy_key, grp in rwy_groups:
        idx = grp.index.values
        times = ts_i64[idx]
        full_df.loc[idx, 'runway_dep_30m'] = _rolling_count(times, w30)

    full_df.drop(columns=['AIRPORT_mvt', 'ADEP_RWY'], inplace=True)
    print("  Congestion features done.")
    return full_df


def compute_historical_features(full_df):
    """Compute historical taxi time statistics with hierarchical fallback."""
    print("\n" + "=" * 60)
    print("STEP 2b: Computing historical taxi time baselines")
    print("=" * 60)

    train_dep_mask = (
        (full_df['is_train'] == 1)
        & (full_df['PHASE_mvt'] == 'DEP')
        & (full_df['TAXITIME_SEC_mvt'].notnull())
        & (full_df['TAXITIME_SEC_mvt'] > 0)
        & (full_df['TAXITIME_SEC_mvt'] < 7200)
    )
    train_dep = full_df[train_dep_mask]

    global_mean = train_dep['TAXITIME_SEC_mvt'].mean()
    global_median = train_dep['TAXITIME_SEC_mvt'].median()
    print(f"  Global mean taxi time: {global_mean:.1f}s, median: {global_median:.1f}s")

    # Level 1: (ADEP, STAND, RUNWAY)
    hist_l1 = train_dep.groupby(['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'])['TAXITIME_SEC_mvt'].agg(
        hist_taxi_l1_mean='mean', hist_taxi_l1_median='median', hist_taxi_l1_count='count',
        hist_taxi_l1_std='std'
    ).reset_index()
    print(f"  Level 1 (ADEP+STAND+RWY): {len(hist_l1):,} groups")

    # Level 2: (ADEP, RUNWAY)
    hist_l2 = train_dep.groupby(['ADEP_mvt', 'RUNWAY_mvt'])['TAXITIME_SEC_mvt'].agg(
        hist_taxi_l2_mean='mean', hist_taxi_l2_median='median', hist_taxi_l2_count='count'
    ).reset_index()
    print(f"  Level 2 (ADEP+RWY): {len(hist_l2):,} groups")

    # Level 3: (ADEP, STAND)
    hist_l3 = train_dep.groupby(['ADEP_mvt', 'STAND_mvt'])['TAXITIME_SEC_mvt'].agg(
        hist_taxi_l3_mean='mean', hist_taxi_l3_median='median'
    ).reset_index()
    print(f"  Level 3 (ADEP+STAND): {len(hist_l3):,} groups")

    # Level 4: (ADEP, AIRCRAFT_TYPE)
    hist_l4 = train_dep.groupby(['ADEP_mvt', 'AIRCRAFT_TYPE_mvt'])['TAXITIME_SEC_mvt'].agg(
        hist_taxi_actype_mean='mean'
    ).reset_index()
    print(f"  Level 4 (ADEP+ACTYPE): {len(hist_l4):,} groups")

    # Level 5: (ADEP, OPERATOR)
    hist_l5 = train_dep.groupby(['ADEP_mvt', 'AIRCRAFT_OPERATOR_flt'])['TAXITIME_SEC_mvt'].agg(
        hist_taxi_operator_mean='mean'
    ).reset_index()
    print(f"  Level 5 (ADEP+OPERATOR): {len(hist_l5):,} groups")

    # Level 6: ADEP alone
    hist_l6 = train_dep.groupby('ADEP_mvt')['TAXITIME_SEC_mvt'].agg(
        hist_taxi_adep_mean='mean', hist_taxi_adep_median='median'
    ).reset_index()
    print(f"  Level 6 (ADEP): {len(hist_l6):,} groups")

    # Merge all levels
    full_df = full_df.merge(hist_l1, on=['ADEP_mvt', 'STAND_mvt', 'RUNWAY_mvt'], how='left')
    full_df = full_df.merge(hist_l2, on=['ADEP_mvt', 'RUNWAY_mvt'], how='left')
    full_df = full_df.merge(hist_l3, on=['ADEP_mvt', 'STAND_mvt'], how='left')
    full_df = full_df.merge(hist_l4, on=['ADEP_mvt', 'AIRCRAFT_TYPE_mvt'], how='left')
    full_df = full_df.merge(hist_l5, on=['ADEP_mvt', 'AIRCRAFT_OPERATOR_flt'], how='left')
    full_df = full_df.merge(hist_l6, on='ADEP_mvt', how='left')

    # Hierarchical fallback for the "best estimate"
    full_df['hist_taxi_best'] = (
        full_df['hist_taxi_l1_mean']
        .fillna(full_df['hist_taxi_l2_mean'])
        .fillna(full_df['hist_taxi_l3_mean'])
        .fillna(full_df['hist_taxi_adep_mean'])
        .fillna(global_mean)
    )

    # Fill remaining nulls
    for col in ['hist_taxi_l1_mean', 'hist_taxi_l1_median', 'hist_taxi_l1_std',
                'hist_taxi_l2_mean', 'hist_taxi_l2_median',
                'hist_taxi_l3_mean', 'hist_taxi_l3_median',
                'hist_taxi_actype_mean', 'hist_taxi_operator_mean',
                'hist_taxi_adep_mean', 'hist_taxi_adep_median']:
        if col in full_df.columns:
            full_df[col] = full_df[col].fillna(global_mean)

    full_df['hist_taxi_l1_count'] = full_df['hist_taxi_l1_count'].fillna(0)
    full_df['hist_taxi_l2_count'] = full_df['hist_taxi_l2_count'].fillna(0)
    full_df['hist_taxi_l1_std'] = full_df['hist_taxi_l1_std'].fillna(
        train_dep['TAXITIME_SEC_mvt'].std()
    )

    return full_df, global_mean


def compute_time_diff_features(full_df, global_mean_taxi):
    """Compute time difference features with null-safe handling."""
    print("\n" + "=" * 60)
    print("STEP 2c: Computing time difference features")
    print("=" * 60)

    time_pairs = [
        ('AOBT_3_flt', 'diff_AOBT'),
        ('EOBT_1_flt', 'diff_EOBT'),
        ('LOBT_flt', 'diff_LOBT'),
        ('IOBT_flt', 'diff_IOBT'),
        ('SCHED_TIME_UTC_mvt', 'diff_SCHED'),
    ]

    for src_col, diff_col in time_pairs:
        if src_col in full_df.columns:
            full_df[diff_col] = (
                full_df['MVT_TIME_UTC_mvt'] - full_df[src_col]
            ).dt.total_seconds()
            null_pct = full_df[diff_col].isnull().mean() * 100
            print(f"  {diff_col}: {null_pct:.1f}% null")

    # Null indicator flag
    full_df['has_flt_plan'] = full_df['EOBT_1_flt'].notnull().astype(np.int8)
    print(f"  has_flt_plan: {full_df['has_flt_plan'].mean()*100:.1f}% have flight plan")

    # Impute nulls with airport-level median diff from training
    train_dep_mask = (full_df['is_train'] == 1) & (full_df['PHASE_mvt'] == 'DEP')
    for diff_col in ['diff_AOBT', 'diff_EOBT', 'diff_LOBT', 'diff_IOBT']:
        if diff_col in full_df.columns:
            airport_medians = full_df[train_dep_mask].groupby('ADEP_mvt')[diff_col].median()
            global_median_diff = full_df[train_dep_mask][diff_col].median()

            null_mask = full_df[diff_col].isnull()
            if null_mask.any():
                fill_vals = full_df.loc[null_mask, 'ADEP_mvt'].map(airport_medians)
                fill_vals = fill_vals.fillna(global_median_diff)
                full_df.loc[null_mask, diff_col] = fill_vals

    # diff_SCHED should have no nulls (SCHED_TIME always available)
    if 'diff_SCHED' in full_df.columns:
        full_df['diff_SCHED'] = full_df['diff_SCHED'].fillna(global_mean_taxi)

    # Interaction features from planning times
    full_df['EOBT_delay'] = (
        full_df['EOBT_1_flt'] - full_df['LOBT_flt']
    ).dt.total_seconds().fillna(0)

    full_df['plan_change'] = (
        full_df['EOBT_1_flt'] - full_df['IOBT_flt']
    ).dt.total_seconds().fillna(0)

    # How late vs scheduled
    full_df['sched_delay'] = (
        full_df['diff_SCHED'] - full_df['diff_EOBT']
    ).fillna(0)

    return full_df


def compute_temporal_features(full_df):
    """Compute temporal features with cyclical encoding."""
    print("\n" + "=" * 60)
    print("STEP 2d: Computing temporal features")
    print("=" * 60)

    full_df['hour'] = full_df['MVT_TIME_UTC_mvt'].dt.hour
    full_df['minute'] = full_df['MVT_TIME_UTC_mvt'].dt.minute
    full_df['dayofweek'] = full_df['MVT_TIME_UTC_mvt'].dt.dayofweek
    full_df['month'] = full_df['MVT_TIME_UTC_mvt'].dt.month
    full_df['day'] = full_df['MVT_TIME_UTC_mvt'].dt.day

    # Cyclical encoding
    full_df['hour_sin'] = np.sin(2 * np.pi * full_df['hour'] / 24)
    full_df['hour_cos'] = np.cos(2 * np.pi * full_df['hour'] / 24)
    full_df['dow_sin'] = np.sin(2 * np.pi * full_df['dayofweek'] / 7)
    full_df['dow_cos'] = np.cos(2 * np.pi * full_df['dayofweek'] / 7)
    full_df['month_sin'] = np.sin(2 * np.pi * full_df['month'] / 12)
    full_df['month_cos'] = np.cos(2 * np.pi * full_df['month'] / 12)

    # Binary flags
    full_df['is_weekend'] = (full_df['dayofweek'] >= 5).astype(np.int8)

    # Time of day bucket (minutes since midnight)
    full_df['minutes_since_midnight'] = full_df['hour'] * 60 + full_df['minute']

    print("  Temporal features computed.")
    return full_df


def build_feature_list():
    """Return the complete feature list for modeling."""
    features = [
        # Time diffs
        'diff_AOBT', 'diff_EOBT', 'diff_LOBT', 'diff_IOBT', 'diff_SCHED',
        'has_flt_plan', 'EOBT_delay', 'plan_change', 'sched_delay',
        # Congestion
        'total_mvt_15m', 'total_mvt_30m', 'total_mvt_60m',
        'dep_count_15m', 'dep_count_30m', 'dep_count_60m',
        'arr_count_30m', 'arr_count_60m',
        'runway_dep_30m',
        # Historical
        'hist_taxi_best',
        'hist_taxi_l1_mean', 'hist_taxi_l1_median', 'hist_taxi_l1_count', 'hist_taxi_l1_std',
        'hist_taxi_l2_mean', 'hist_taxi_l2_median', 'hist_taxi_l2_count',
        'hist_taxi_l3_mean', 'hist_taxi_l3_median',
        'hist_taxi_actype_mean', 'hist_taxi_operator_mean',
        'hist_taxi_adep_mean', 'hist_taxi_adep_median',
        # Temporal
        'hour', 'minute', 'dayofweek', 'month', 'day',
        'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos',
        'is_weekend', 'minutes_since_midnight',
        # Categoricals
    ] + CAT_COLS

    return features


# ═══════════════════════════════════════════════════════════════════════════
# 3. MODEL TRAINING & TUNING
# ═══════════════════════════════════════════════════════════════════════════

def get_cv_splits(X, n_splits=N_CV_FOLDS):
    """Get TimeSeriesSplit indices."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    return list(tscv.split(X))


def train_lgbm(X_train, y_train, cv_splits, cat_features, tune=True):
    """Train LightGBM with optional Optuna tuning."""
    print("\n--- LightGBM ---")

    if tune:
        def objective(trial):
            params = {
                'objective': 'regression',
                'device': 'gpu',
                'metric': 'rmse',
                'verbosity': -1,
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                'num_leaves': trial.suggest_int('num_leaves', 31, 255),
                'max_depth': trial.suggest_int('max_depth', 5, 12),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 100),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'n_estimators': 2000,
            }

            scores = []
            for train_idx, val_idx in cv_splits:
                X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
                X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

                model = lgb.LGBMRegressor(**params)
                model.fit(
                    X_tr, y_tr,
                    eval_set=[(X_va, y_va)],
                    callbacks=[lgb.early_stopping(50, verbose=False)]
                )
                preds = model.predict(X_va)
                scores.append(root_mean_squared_error(y_va, preds))

            return np.mean(scores)

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)
        best_params = study.best_params
        print(f"  Best Optuna RMSE: {study.best_value:.4f}")
        print(f"  Best params: {best_params}")
    else:
        # Pre-tuned params from Optuna (best RMSE: 230.31)
        best_params = {
            'learning_rate': 0.011694626723487086,
            'num_leaves': 237,
            'max_depth': 11,
            'min_child_samples': 20,
            'reg_alpha': 0.017277851820546735,
            'reg_lambda': 6.3983940946555285e-06,
            'colsample_bytree': 0.6015599705519894,
            'subsample': 0.9560095098046587,
            'device': 'gpu',
        }

    # Final CV with best params to get OOF predictions and best iteration
    best_params.update({
        'objective': 'regression',
                'device': 'gpu',
        'metric': 'rmse',
        'verbosity': -1,
        'n_estimators': 2000,
    })

    oof_preds = np.zeros(len(X_train))
    best_iters = []
    cv_scores = []

    for fold, (train_idx, val_idx) in enumerate(cv_splits):
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_va, y_va = X_train.iloc[val_idx], y_train.iloc[val_idx]

        model = lgb.LGBMRegressor(**best_params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )

        preds = model.predict(X_va)
        oof_preds[val_idx] = preds
        rmse = root_mean_squared_error(y_va, preds)
        cv_scores.append(rmse)
        best_iters.append(model.best_iteration_)
        print(f"  Fold {fold+1}: RMSE = {rmse:.4f} (iter {model.best_iteration_})")

    avg_rmse = np.mean(cv_scores)
    avg_iter = int(np.mean(best_iters))
    print(f"  Average CV RMSE: {avg_rmse:.4f}")

    # Train final model
    best_params['n_estimators'] = avg_iter
    final_model = lgb.LGBMRegressor(**best_params)
    final_model.fit(X_train, y_train)

    return final_model, oof_preds, avg_rmse


def train_xgboost(X_train, y_train, cv_splits, cat_features, tune=True):
    """Train XGBoost with optional Optuna tuning."""
    print("\n--- XGBoost ---")

    # XGBoost needs label-encoded categoricals
    label_encoders = {}
    X_train_xgb = X_train.copy()
    for col in cat_features:
        le = LabelEncoder()
        X_train_xgb[col] = le.fit_transform(X_train_xgb[col].astype(str))
        label_encoders[col] = le

    if tune:
        def objective(trial):
            params = {
                'objective': 'reg:squarederror',
                'tree_method': 'hist',
                'device': 'cuda',
                'eval_metric': 'rmse',
                'verbosity': 0,
                'tree_method': 'hist',
                'enable_categorical': False,
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                'max_depth': trial.suggest_int('max_depth', 5, 12),
                'min_child_weight': trial.suggest_int('min_child_weight', 5, 50),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'n_estimators': 2000,
                'early_stopping_rounds': 50,
            }

            scores = []
            for train_idx, val_idx in cv_splits:
                X_tr = X_train_xgb.iloc[train_idx]
                y_tr = y_train.iloc[train_idx]
                X_va = X_train_xgb.iloc[val_idx]
                y_va = y_train.iloc[val_idx]

                model = xgb.XGBRegressor(**params)
                model.fit(
                    X_tr, y_tr,
                    eval_set=[(X_va, y_va)],
                    verbose=False
                )
                preds = model.predict(X_va)
                scores.append(root_mean_squared_error(y_va, preds))

            return np.mean(scores)

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)
        best_params = study.best_params
        print(f"  Best Optuna RMSE: {study.best_value:.4f}")
        print(f"  Best params: {best_params}")
    else:
        # Pre-tuned params from Optuna (best RMSE: 229.37)
        best_params = {
            'learning_rate': 0.014836597177754825,
            'max_depth': 11,
            'min_child_weight': 31,
            'reg_alpha': 0.015449322758328806,
            'reg_lambda': 0.000308976429579309,
            'colsample_bytree': 0.50010785666971,
            'subsample': 0.8503826046899864,
        }

    best_params.update({
        'objective': 'reg:squarederror',
                'tree_method': 'hist',
                'device': 'cuda',
        'eval_metric': 'rmse',
        'verbosity': 0,
        'tree_method': 'hist',
        'enable_categorical': False,
        'n_estimators': 2000,
        'early_stopping_rounds': 50,
    })

    oof_preds = np.zeros(len(X_train_xgb))
    best_iters = []
    cv_scores = []

    for fold, (train_idx, val_idx) in enumerate(cv_splits):
        X_tr = X_train_xgb.iloc[train_idx]
        y_tr = y_train.iloc[train_idx]
        X_va = X_train_xgb.iloc[val_idx]
        y_va = y_train.iloc[val_idx]

        model = xgb.XGBRegressor(**best_params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False
        )
        preds = model.predict(X_va)
        oof_preds[val_idx] = preds
        rmse = root_mean_squared_error(y_va, preds)
        cv_scores.append(rmse)
        best_iters.append(model.best_iteration)
        print(f"  Fold {fold+1}: RMSE = {rmse:.4f} (iter {model.best_iteration})")

    avg_rmse = np.mean(cv_scores)
    avg_iter = int(np.mean(best_iters))
    print(f"  Average CV RMSE: {avg_rmse:.4f}")

    final_params = {k: v for k, v in best_params.items() if k != 'early_stopping_rounds'}
    final_params['n_estimators'] = avg_iter
    final_model = xgb.XGBRegressor(**final_params)
    final_model.fit(X_train_xgb, y_train, verbose=False)

    return final_model, label_encoders, oof_preds, avg_rmse


def train_catboost(X_train, y_train, cv_splits, cat_features, tune=True):
    """Train CatBoost with optional Optuna tuning."""
    print("\n--- CatBoost ---")

    X_train_cb = X_train.copy()
    for col in cat_features:
        X_train_cb[col] = X_train_cb[col].astype(str)

    cat_indices = [X_train_cb.columns.tolist().index(c) for c in cat_features]

    if tune:
        def objective(trial):
            params = {
                'loss_function': 'RMSE',
                'task_type': 'GPU',
                'verbose': 0,
                'random_seed': SEED,
                'cat_features': cat_indices,
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                'depth': trial.suggest_int('depth', 5, 10),
                'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-3, 10.0, log=True),
                'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 10, 100),
                'iterations': 2000,
            }

            scores = []
            for train_idx, val_idx in cv_splits:
                X_tr = X_train_cb.iloc[train_idx]
                y_tr = y_train.iloc[train_idx]
                X_va = X_train_cb.iloc[val_idx]
                y_va = y_train.iloc[val_idx]

                model = CatBoostRegressor(**params)
                model.fit(
                    X_tr, y_tr,
                    eval_set=(X_va, y_va),
                    early_stopping_rounds=50,
                    verbose=0,
                )
                preds = model.predict(X_va)
                scores.append(root_mean_squared_error(y_va, preds))

            return np.mean(scores)

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=True)
        best_params = study.best_params
        print(f"  Best Optuna RMSE: {study.best_value:.4f}")
        print(f"  Best params: {best_params}")
    else:
        # Reasonable defaults matching LGB/XGB Optuna patterns
        best_params = {
            'learning_rate': 0.03,
            'depth': 10,
            'l2_leaf_reg': 0.01,
            'min_data_in_leaf': 25,
        }

    best_params.update({
        'loss_function': 'RMSE',
        'verbose': 0,
        'random_seed': SEED,
        'cat_features': cat_indices,
        'iterations': 2000,
    })

    oof_preds = np.zeros(len(X_train_cb))
    best_iters = []
    cv_scores = []

    for fold, (train_idx, val_idx) in enumerate(cv_splits):
        X_tr = X_train_cb.iloc[train_idx]
        y_tr = y_train.iloc[train_idx]
        X_va = X_train_cb.iloc[val_idx]
        y_va = y_train.iloc[val_idx]

        model = CatBoostRegressor(**best_params)
        model.fit(
            X_tr, y_tr,
            eval_set=(X_va, y_va),
            early_stopping_rounds=50,
            verbose=0,
        )
        preds = model.predict(X_va)
        oof_preds[val_idx] = preds
        rmse = root_mean_squared_error(y_va, preds)
        cv_scores.append(rmse)
        best_iters.append(model.best_iteration_)
        print(f"  Fold {fold+1}: RMSE = {rmse:.4f} (iter {model.best_iteration_})")

    avg_rmse = np.mean(cv_scores)
    avg_iter = int(np.mean(best_iters))
    print(f"  Average CV RMSE: {avg_rmse:.4f}")

    best_params['iterations'] = avg_iter
    final_model = CatBoostRegressor(**best_params)
    final_model.fit(X_train_cb, y_train, verbose=0)

    return final_model, oof_preds, avg_rmse


# ═══════════════════════════════════════════════════════════════════════════
# 4. ENSEMBLE & PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

def optimize_ensemble_weights(oof_lgb, oof_xgb, oof_cb, y_true, valid_mask):
    """Find optimal ensemble weights using OOF predictions."""
    print("\n" + "=" * 60)
    print("STEP 4: Optimizing ensemble weights")
    print("=" * 60)

    # Only use the last fold's OOF for weight optimization (most representative)
    m = valid_mask
    y = y_true[m]

    best_rmse = float('inf')
    best_w = (1/3, 1/3, 1/3)

    # Grid search over weights
    for w1 in np.arange(0.1, 0.8, 0.05):
        for w2 in np.arange(0.1, 0.8 - w1, 0.05):
            w3 = 1.0 - w1 - w2
            if w3 < 0.05:
                continue
            blend = w1 * oof_lgb[m] + w2 * oof_xgb[m] + w3 * oof_cb[m]
            rmse = root_mean_squared_error(y, blend)
            if rmse < best_rmse:
                best_rmse = rmse
                best_w = (w1, w2, w3)

    print(f"  Best ensemble weights: LGB={best_w[0]:.2f}, XGB={best_w[1]:.2f}, CB={best_w[2]:.2f}")
    print(f"  Best ensemble RMSE (on OOF): {best_rmse:.4f}")
    return best_w


def predict_ensemble(lgb_model, xgb_model, xgb_encoders, cb_model,
                     X_test, cat_features, weights):
    """Generate ensemble predictions on test data."""
    # LightGBM prediction
    pred_lgb = lgb_model.predict(X_test)

    # XGBoost prediction (needs label encoding)
    X_test_xgb = X_test.copy()
    for col in cat_features:
        le = xgb_encoders[col]
        X_test_xgb[col] = X_test_xgb[col].astype(str).map(
            dict(zip(le.classes_, le.transform(le.classes_)))
        )
        # Handle unseen categories
        X_test_xgb[col] = X_test_xgb[col].fillna(-1).astype(int)
    pred_xgb = xgb_model.predict(X_test_xgb)

    # CatBoost prediction
    X_test_cb = X_test.copy()
    for col in cat_features:
        X_test_cb[col] = X_test_cb[col].astype(str)
    pred_cb = cb_model.predict(X_test_cb)

    # Weighted ensemble
    pred_final = weights[0] * pred_lgb + weights[1] * pred_xgb + weights[2] * pred_cb
    return pred_final, pred_lgb, pred_xgb, pred_cb


# ═══════════════════════════════════════════════════════════════════════════
# 5. MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def main():
    start_time = time.time()

    # --- LOAD ---
    full_df = load_all_data()

    # --- FEATURE ENGINEERING ---
    full_df = compute_congestion_features(full_df)
    full_df, global_mean_taxi = compute_historical_features(full_df)
    full_df = compute_time_diff_features(full_df, global_mean_taxi)
    full_df = compute_temporal_features(full_df)

    features = build_feature_list()

    # Ensure categoricals are category dtype for LightGBM/CatBoost
    for col in CAT_COLS:
        full_df[col] = full_df[col].astype('category')

    # --- SPLIT ---
    print("\n" + "=" * 60)
    print("STEP 3: Preparing train/test splits")
    print("=" * 60)

    train_df = full_df[
        (full_df['is_train'] == 1) & (full_df['PHASE_mvt'] == 'DEP')
    ].copy()
    test_df = full_df[
        (full_df['is_train'] == 0) & (full_df['PHASE_mvt'] == 'DEP')
    ].copy()

    del full_df
    gc.collect()

    # Outlier removal
    before = len(train_df)
    train_df = train_df[
        (train_df['TAXITIME_SEC_mvt'] > 0) & (train_df['TAXITIME_SEC_mvt'] < 7200)
    ].copy()
    print(f"  Outlier removal: {before:,} → {len(train_df):,} ({before - len(train_df):,} removed)")

    # Sort chronologically for TimeSeriesSplit
    train_df = train_df.sort_values('MVT_TIME_UTC_mvt').reset_index(drop=True)

    X_train = train_df[features]
    y_train = train_df['TAXITIME_SEC_mvt'].astype(float)
    X_test = test_df[features]

    print(f"  Training set: {X_train.shape}")
    print(f"  Test set: {X_test.shape}")
    print(f"  Features: {len(features)}")

    # Check for any remaining nulls in features
    null_counts = X_train.isnull().sum()
    null_cols = null_counts[null_counts > 0]
    if len(null_cols) > 0:
        print(f"\n  WARNING: Remaining nulls in features:")
        print(null_cols)
        # Fill categorical nulls with 'UNKNOWN'
        for col in CAT_COLS:
            if col in X_train.columns and X_train[col].isnull().any():
                if 'UNKNOWN' not in X_train[col].cat.categories:
                    X_train[col] = X_train[col].cat.add_categories('UNKNOWN')
                X_train[col] = X_train[col].fillna('UNKNOWN')
            if col in X_test.columns and X_test[col].isnull().any():
                if 'UNKNOWN' not in X_test[col].cat.categories:
                    X_test[col] = X_test[col].cat.add_categories('UNKNOWN')
                X_test[col] = X_test[col].fillna('UNKNOWN')
        # Fill remaining numeric nulls with 0
        numeric_cols = [c for c in X_train.columns if c not in CAT_COLS]
        X_train[numeric_cols] = X_train[numeric_cols].fillna(0)
        X_test[numeric_cols] = X_test[numeric_cols].fillna(0)

    # --- CV SPLITS ---
    cv_splits = get_cv_splits(X_train)

    # --- TRAIN MODELS ---
    # Using pre-tuned hyperparameters from previous Optuna run to save time
    print("\n" + "=" * 60)
    print("STEP 3: Training models with pre-tuned hyperparameters")
    print("=" * 60)

    lgb_model, oof_lgb, lgb_rmse = train_lgbm(
        X_train, y_train, cv_splits, CAT_COLS, tune=False
    )

    xgb_model, xgb_encoders, oof_xgb, xgb_rmse = train_xgboost(
        X_train, y_train, cv_splits, CAT_COLS, tune=False
    )

    cb_model, oof_cb, cb_rmse = train_catboost(
        X_train, y_train, cv_splits, CAT_COLS, tune=False
    )

    # --- ENSEMBLE ---
    # Use last fold's validation indices for weight optimization
    last_fold_val = cv_splits[-1][1]
    weights = optimize_ensemble_weights(
        oof_lgb, oof_xgb, oof_cb, y_train.values, last_fold_val
    )

    # Compute full OOF ensemble RMSE
    # Only compute on samples that have all 3 OOF predictions (last 3 folds overlap)
    valid_oof = (oof_lgb != 0) & (oof_xgb != 0) & (oof_cb != 0)
    if valid_oof.sum() > 0:
        ens_oof = weights[0] * oof_lgb[valid_oof] + weights[1] * oof_xgb[valid_oof] + weights[2] * oof_cb[valid_oof]
        ens_rmse = root_mean_squared_error(y_train.values[valid_oof], ens_oof)
        print(f"\n  Ensemble OOF RMSE (overlapping folds): {ens_rmse:.4f}")

    # --- PREDICT ---
    print("\n" + "=" * 60)
    print("STEP 5: Generating predictions")
    print("=" * 60)

    test_preds, pred_lgb, pred_xgb, pred_cb = predict_ensemble(
        lgb_model, xgb_model, xgb_encoders, cb_model,
        X_test, CAT_COLS, weights
    )

    # Post-processing
    test_preds = np.clip(test_preds, 0, None)

    # Per-airport percentile clipping
    train_dep_stats = train_df.groupby('ADEP_mvt')['TAXITIME_SEC_mvt'].agg(
        p01=lambda x: x.quantile(0.01),
        p99=lambda x: x.quantile(0.99)
    ).to_dict()

    for airport in test_df['ADEP_mvt'].unique():
        airport_mask = test_df['ADEP_mvt'] == airport
        if airport in train_df['ADEP_mvt'].values:
            p01 = train_dep_stats['p01'].get(airport, 0)
            p99 = train_dep_stats['p99'].get(airport, 7200)
            test_preds[airport_mask.values] = np.clip(
                test_preds[airport_mask.values], p01, p99
            )

    test_df = test_df.copy()
    test_df['TAXITIME_SEC_mvt'] = test_preds

    print(f"  Prediction stats: mean={test_preds.mean():.1f}, std={test_preds.std():.1f}")
    print(f"  min={test_preds.min():.1f}, max={test_preds.max():.1f}")
    print(f"  Null predictions: {np.isnan(test_preds).sum()}")

    # --- SUBMISSION ---
    print("\n" + "=" * 60)
    print("STEP 6: Creating submission")
    print("=" * 60)

    sub_path = os.path.join(DATA_DIR, 'submitting.parquet')
    df_sub = pd.read_parquet(sub_path)[['MVT_ID_mvt']]

    pred_df = test_df[['MVT_ID_mvt', 'TAXITIME_SEC_mvt']]
    df_sub = pd.merge(df_sub, pred_df, on='MVT_ID_mvt', how='left')

    # Check for unfilled submission rows
    null_subs = df_sub['TAXITIME_SEC_mvt'].isnull().sum()
    if null_subs > 0:
        print(f"  WARNING: {null_subs} unfilled rows - filling with global mean")
        df_sub['TAXITIME_SEC_mvt'] = df_sub['TAXITIME_SEC_mvt'].fillna(global_mean_taxi)

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, 'peaceful-bridge_v4.parquet')
    df_sub.to_parquet(out_path, index=False)

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"DONE! Submission saved to {out_path}")
    print(f"Total time: {elapsed/60:.1f} minutes")
    print(f"{'=' * 60}")

    # Print feature importances from LightGBM
    print("\nTop 20 LightGBM Feature Importances:")
    imp = pd.DataFrame({
        'feature': features,
        'importance': lgb_model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(imp.head(20).to_string(index=False))

    # Summary
    print(f"\n{'=' * 60}")
    print(f"SUMMARY")
    print(f"{'=' * 60}")
    print(f"  LightGBM CV RMSE:  {lgb_rmse:.4f}")
    print(f"  XGBoost CV RMSE:   {xgb_rmse:.4f}")
    print(f"  CatBoost CV RMSE:  {cb_rmse:.4f}")
    print(f"  Ensemble weights:  LGB={weights[0]:.2f}, XGB={weights[1]:.2f}, CB={weights[2]:.2f}")
    if valid_oof.sum() > 0:
        print(f"  Ensemble OOF RMSE: {ens_rmse:.4f}")
    print(f"  Submission rows:   {len(df_sub):,}")
    print(f"  Null predictions:  {df_sub['TAXITIME_SEC_mvt'].isnull().sum()}")


if __name__ == '__main__':
    main()

# Approach V4: Ensemble with Rich Feature Engineering

## Overview
V4 combines the best elements of V1 and V3, adds significant feature engineering,
and uses a 3-model ensemble (LightGBM + XGBoost + CatBoost) with Optuna hyperparameter tuning.

## Key Learnings from Previous Approaches

### V1 Issues
- Used time-diff features (diff_AOBT, diff_EOBT, etc.) which ARE available in ranking data (98.5%)
- However, over-relied on diff_AOBT as ~1:1 proxy for taxi time
- Simple temporal validation (9/10 month split) didn't catch generalization issues
- Score: 539 RMSE on leaderboard (vs 272 local CV)

### V3 (peaceful-bridge_v3) Issues
- Correctly added congestion + historical features
- Incorrectly removed ALL time-diff features → lost ~35 RMSE
- Better CV: 300.5 RMSE with TimeSeriesSplit, but still far from top

## V4 Feature Set (45+ features)

### Time Difference Features (from V1, with null handling)
- diff_EOBT, diff_LOBT, diff_IOBT, diff_SCHED, diff_AOBT
- has_flt_plan flag (null indicator)
- Imputation: airport-level median for nulls (1.5% of test data)
- Interaction: EOBT_delay, plan_change, sched_delay

### Congestion Features (from V3, expanded)
- Airport-level: total_mvt_15m/30m/60m, dep_count_15m/30m/60m, arr_count_30m/60m
- Runway-level: runway_dep_30m
- Uses both departures AND arrivals for computing ground traffic density

### Historical Target Encoding (hierarchical, 6 levels)
- L1: (ADEP, STAND, RUNWAY) → mean, median, count, std
- L2: (ADEP, RUNWAY) → mean, median, count
- L3: (ADEP, STAND) → mean, median
- L4: (ADEP, AIRCRAFT_TYPE) → mean
- L5: (ADEP, OPERATOR) → mean
- L6: ADEP → mean, median
- Best estimate: hierarchical fallback L1→L2→L3→L6→global

### Temporal Features (expanded)
- Basic: hour, minute, dayofweek, month, day
- Cyclical: hour_sin/cos, dow_sin/cos, month_sin/cos
- Binary: is_weekend
- Continuous: minutes_since_midnight

### Categorical Features (9 total)
- ADEP_mvt, RUNWAY_mvt, STAND_mvt, AIRCRAFT_TYPE_mvt
- FLIGHT_RULE_mvt, MARKET_SEGMENT_flt, AIRCRAFT_OPERATOR_flt
- WK_TBL_CAT_flt, FLIGHT_TYPE_flt (new)

## Model Architecture

### 3-Model Ensemble
1. **LightGBM** - native categorical support, fast training
2. **XGBoost** - different tree-building strategy, label-encoded categoricals
3. **CatBoost** - ordered boosting, native categorical pools

### Tuning
- Optuna Bayesian optimization (40 trials per model)
- Parameters tuned: learning_rate, tree depth/leaves, regularization, sampling rates

### Validation
- 5-fold TimeSeriesSplit
- Early stopping (50 rounds) per fold
- Average best iteration across folds for final retraining

### Ensemble Weighting
- Grid search over weight combinations on last fold's OOF predictions
- Weighted average of 3 model predictions

### Post-processing
- Clip predictions to [0, ∞)
- Per-airport p1/p99 bounds from training data

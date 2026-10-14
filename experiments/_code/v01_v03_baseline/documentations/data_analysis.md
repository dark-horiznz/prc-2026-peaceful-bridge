# PRC Data Challenge 2026 - Data Analysis

## Target Variable
- **Target**: `TAXITIME_SEC_mvt` (taxi-out time for departures, `PHASE_mvt = 'DEP'`).
- **Nature**: Continuous variable. There are some outliers (up to 87,000+ seconds) and negative values. Outlier handling is needed.

## Key Features
- **Timestamps**: `MVT_TIME_UTC_mvt` is available (Actual Take-off Time). `BLOCK_TIME_UTC_mvt` (Actual Off-Block Time) is missing.
- **Flight Plan Estimates**: `AOBT_3_flt` (Actual Off-Block Time from M3 trajectory), `EOBT_1_flt`, `LOBT_flt`, `IOBT_flt`. 
  - `MVT_TIME_UTC_mvt - AOBT_3_flt` has an MAE of ~237 seconds with the target, making it a very strong baseline feature.
- **Categoricals**: `ADEP_mvt` (Departure Airport - 10 major European airports), `RUNWAY_mvt`, `STAND_mvt`, `AIRCRAFT_TYPE_mvt`, `AIRCRAFT_OPERATOR_flt`, `MARKET_SEGMENT_flt`.

## Data Volume
- ~150K departures per month -> ~1.8M rows for 12 months.
- Easily fits in memory for gradient boosting (LightGBM/XGBoost).

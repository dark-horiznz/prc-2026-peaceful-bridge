# Approach v1: LightGBM Baseline

## Model Selection
LightGBM is chosen because it handles categorical variables natively, is very fast, and robust to outliers. We use `RMSE` as the objective since it's the competition metric.

## Feature Engineering
1. **Time differences** (in seconds) between `MVT_TIME_UTC_mvt` and:
   - `AOBT_3_flt`
   - `EOBT_1_flt`
   - `LOBT_flt`
   - `IOBT_flt`
   - `SCHED_TIME_UTC_mvt`
2. **Datetime components** from `MVT_TIME_UTC_mvt`:
   - `hour`
   - `minute`
   - `dayofweek`
   - `month`
3. **Categorical Features**:
   - `ADEP_mvt`, `RUNWAY_mvt`, `STAND_mvt`, `AIRCRAFT_TYPE_mvt`
   - `FLIGHT_RULE_mvt`, `MARKET_SEGMENT_flt`, `AIRCRAFT_OPERATOR_flt`, `WK_TBL_CAT_flt`

## Data Preprocessing
- Filter `PHASE_mvt == 'DEP'`.
- Clip `TAXITIME_SEC_mvt` between 0 and 7200 (2 hours) during training to avoid huge outliers skewing the RMSE.

## Validation Strategy
Train on Jan - Oct 2025. Validate on Nov - Dec 2025.

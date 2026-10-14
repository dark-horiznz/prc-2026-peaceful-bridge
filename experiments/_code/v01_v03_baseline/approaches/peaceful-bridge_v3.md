# PRC Challenge v3 Approach

## Overview
After observing a large discrepancy between the `v1` local cross-validation score (~272) and the live leaderboard score (~539), we analyzed the feature importance and dataset null patterns.

We identified severe target leakage originating from utilizing differences between actual movement time (`MVT_TIME_UTC_mvt`) and various flight plan estimated off-block times (such as `AOBT_3_flt` and `EOBT_1_flt`). In the unseen test scenario, `AOBT` is either not available or heavily shifted, causing our tree model to catastrophically fail on unseen leaderboard data.

## v3 Enhancements
1. **Removed Flight Plan Time Gaps**: All leaky differences (`diff_AOBT`, `diff_EOBT`, `diff_IOBT`, `diff_LOBT`) were dropped.
2. **Historical Averages**: For each airport (`ADEP_mvt`), runway (`RUNWAY_mvt`), and stand (`STAND_mvt`), we computed historical taxi times on the training set to serve as a robust baseline for prediction.
3. **Airport Congestion**: Implemented rolling window counts (30-minute and 60-minute) of all movements (departures and arrivals) at the airport to dynamically represent traffic delays without leaking target data.
4. **TimeSeries Validation**: Migrated from a simple train/val split to a 3-fold TimeSeriesSplit to validate how well the model generalizes across time.

## Results
- **Validation RMSE**: ~300.51
- This score is slightly higher locally, but is expected to represent the true generalization error much better than `v1`.

## Files
- Training Script: `src/peaceful-bridge_v3.py`
- Submission: `submissions/peaceful-bridge_v3/peaceful-bridge_v3.parquet`

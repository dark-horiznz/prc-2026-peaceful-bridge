# Local residual-feature research — PRC 2026

Started 2026-10-06 14:28 UTC; deadline 16:08 UTC. Last updated 2026-10-06 15:15:21 UTC. All experiments are local; input files are read-only and outputs are in this directory. No network or submission actions.

## Results and qualification

**No completed feature set meets the requested criterion.** 14 sets evaluated at both shrink values.

Largest pooled ordinary MSE gain **relative to its same-shrink control**: **arrival_ground at shrink 1**, 0.412%, 6/6 positive folds, RMSE 190.101531 s. Uncorrected F is 189.896416 s.

Lowest candidate ordinary RMSE: **trace_queue at shrink 0.5**, **189.854825 s**, 0.314% MSE improvement vs control and 0.044% vs F. Screening decisions use control; absolute performance is shown to avoid mistaking control calibration loss for a gain over F.

Positive gain means lower MSE than F + airport control at the **same shrink**. Qualifies if ordinary MSE improves ≥1% overall with ≥4/6 positive folds, or ≥3% at one airport with ≥4/6 positive airport folds. A fold win means any positive MSE improvement; the percentage threshold applies to the pooled population. Both shrink values are reported, not chosen independently per fold.

| family | shrink | overall_gain_pct | overall_fold_wins | qualifying_airports | qualifies |
|---|---|---|---|---|---|
| airline_queue | 1.000 | 0.046 | 5 |  | False |
| airline_queue | 0.500 | 0.076 | 5 |  | False |
| service_history | 1.000 | 0.026 | 4 |  | False |
| service_history | 0.500 | 0.060 | 4 |  | False |
| banks_structure | 1.000 | -0.185 | 1 |  | False |
| banks_structure | 0.500 | -0.061 | 1 |  | False |
| queue | 1.000 | 0.110 | 4 |  | False |
| queue | 0.500 | 0.237 | 6 |  | False |
| ops_airline | 1.000 | -0.524 | 2 |  | False |
| ops_airline | 0.500 | -0.200 | 2 |  | False |
| rotation | 1.000 | -0.040 | 2 |  | False |
| rotation | 0.500 | -0.004 | 4 |  | False |
| runway_sequence | 1.000 | -0.117 | 3 |  | False |
| runway_sequence | 0.500 | -0.005 | 3 |  | False |
| trace_state | 1.000 | 0.064 | 3 |  | False |
| trace_state | 0.500 | 0.053 | 5 |  | False |
| nmstate | 1.000 | -0.696 | 4 |  | False |
| nmstate | 0.500 | -0.212 | 4 |  | False |
| banks | 1.000 | -0.838 | 1 |  | False |
| banks | 0.500 | -0.344 | 1 |  | False |
| trace_queue | 1.000 | 0.340 | 6 |  | False |
| trace_queue | 0.500 | 0.314 | 6 |  | False |
| queue_position | 1.000 | 0.205 | 5 |  | False |
| queue_position | 0.500 | 0.220 | 5 |  | False |
| ops | 1.000 | -0.657 | 2 |  | False |
| ops | 0.500 | -0.244 | 3 |  | False |
| arrival_ground | 1.000 | 0.412 | 6 |  | False |
| arrival_ground | 0.500 | 0.272 | 6 |  | False |

## Population and fixed protocol

- 2,085,047 training departures, 344,841 2026 departures; unique movement ID joins. Six month pairs: 1-7, 2-8, 3-9, 4-10, 5-11, 6-12. No train/held-out month overlap.
- Training target: clip(y−F, −1800,1800) on **all** 2025 rows. Score separately ordinary y≤7200 and all rows. Negative labels are retained per the supplied definition.
- Fixed LightGBM: 300 trees, learning rate .04, 31 leaves, min child 240, max bin 127, row/column fractions .9, L1 .1/L2 4. Same fold seeds for every experiment, ≤6 threads. No held-out early stopping, no tuning by fold and no training subsampling beyond the fixed tree row fraction.
- Control: F + categorical airport. Candidates add only their family. Existing runway-order/same-stand arrival tables are not re-added. All supplied 2025 F predictions are OOF; 2026 F predictions are supplied rank predictions.
- Feature builder never reads departure BLOCK_TIME_UTC or TAXITIME_SEC. Arrival block is read through an ARR-only filter. y is read only by the evaluator. UTC datetime microseconds are explicitly converted to nanoseconds before Unix seconds.
- Previous-event state uses strict event time < query time, excluding self and same-timestamp movements. Schedule-centered banks intentionally use the available complete movement context. This is retrospective competition inference, not a claim of live pre-takeoff availability.

## Overall RMSE (seconds) and MSE gain vs control

| family | shrink | scope | n | mse | rmse | mse_gain_pct | mse_gain_vs_F_pct |
|---|---|---|---|---|---|---|---|
| F | 0.000 | ordinary | 2084463 | 36060.649 | 189.896 | nan | 0.000 |
| F | 0.000 | all | 2085047 | 53437.429 | 231.165 | nan | 0.000 |
| airline_queue | 1.000 | ordinary | 2084463 | 36271.366 | 190.450 | 0.046 | -0.584 |
| airline_queue | 1.000 | all | 2085047 | 53645.384 | 231.615 | 0.039 | -0.389 |
| airline_queue | 0.500 | ordinary | 2084463 | 36130.939 | 190.081 | 0.076 | -0.195 |
| airline_queue | 0.500 | all | 2085047 | 53506.247 | 231.314 | 0.056 | -0.129 |
| arrival_ground | 1.000 | ordinary | 2084463 | 36138.592 | 190.102 | 0.412 | -0.216 |
| arrival_ground | 1.000 | all | 2085047 | 53510.109 | 231.323 | 0.291 | -0.136 |
| arrival_ground | 0.500 | ordinary | 2084463 | 36060.105 | 189.895 | 0.272 | 0.002 |
| arrival_ground | 0.500 | all | 2085047 | 53433.886 | 231.158 | 0.191 | 0.007 |
| banks | 1.000 | ordinary | 2084463 | 36592.086 | 191.291 | -0.838 | -1.474 |
| banks | 1.000 | all | 2085047 | 53978.892 | 232.334 | -0.582 | -1.013 |
| banks | 0.500 | ordinary | 2084463 | 36282.940 | 190.481 | -0.344 | -0.616 |
| banks | 0.500 | all | 2085047 | 53663.356 | 231.654 | -0.238 | -0.423 |
| banks_structure | 1.000 | ordinary | 2084463 | 36355.108 | 190.670 | -0.185 | -0.817 |
| banks_structure | 1.000 | all | 2085047 | 53730.345 | 231.798 | -0.119 | -0.548 |
| banks_structure | 0.500 | ordinary | 2084463 | 36180.764 | 190.212 | -0.061 | -0.333 |
| banks_structure | 0.500 | all | 2085047 | 53555.669 | 231.421 | -0.037 | -0.221 |
| control | 1.000 | ordinary | 2084463 | 36287.955 | 190.494 | 0.000 | -0.630 |
| control | 1.000 | all | 2085047 | 53666.427 | 231.660 | 0.000 | -0.429 |
| control | 0.500 | ordinary | 2084463 | 36158.558 | 190.154 | 0.000 | -0.272 |
| control | 0.500 | all | 2085047 | 53536.127 | 231.379 | 0.000 | -0.185 |
| nmstate | 1.000 | ordinary | 2084463 | 36540.618 | 191.156 | -0.696 | -1.331 |
| nmstate | 1.000 | all | 2085047 | 53963.133 | 232.300 | -0.553 | -0.984 |
| nmstate | 0.500 | ordinary | 2084463 | 36235.269 | 190.356 | -0.212 | -0.484 |
| nmstate | 0.500 | all | 2085047 | 53633.083 | 231.588 | -0.181 | -0.366 |
| ops | 1.000 | ordinary | 2084463 | 36526.370 | 191.119 | -0.657 | -1.291 |
| ops | 1.000 | all | 2085047 | 53877.882 | 232.116 | -0.394 | -0.824 |
| ops | 0.500 | ordinary | 2084463 | 36246.758 | 190.386 | -0.244 | -0.516 |
| ops | 0.500 | all | 2085047 | 53609.730 | 231.538 | -0.137 | -0.322 |
| ops_airline | 1.000 | ordinary | 2084463 | 36478.273 | 190.993 | -0.524 | -1.158 |
| ops_airline | 1.000 | all | 2085047 | 53846.976 | 232.050 | -0.336 | -0.766 |
| ops_airline | 0.500 | ordinary | 2084463 | 36230.895 | 190.344 | -0.200 | -0.472 |
| ops_airline | 0.500 | all | 2085047 | 53603.266 | 231.524 | -0.125 | -0.310 |
| queue | 1.000 | ordinary | 2084463 | 36248.201 | 190.390 | 0.110 | -0.520 |
| queue | 1.000 | all | 2085047 | 53543.625 | 231.395 | 0.229 | -0.199 |
| queue | 0.500 | ordinary | 2084463 | 36073.043 | 189.929 | 0.237 | -0.034 |
| queue | 0.500 | all | 2085047 | 53406.742 | 231.099 | 0.242 | 0.057 |
| queue_position | 1.000 | ordinary | 2084463 | 36213.596 | 190.299 | 0.205 | -0.424 |
| queue_position | 1.000 | all | 2085047 | 53508.275 | 231.319 | 0.295 | -0.133 |
| queue_position | 0.500 | ordinary | 2084463 | 36079.179 | 189.945 | 0.220 | -0.051 |
| queue_position | 0.500 | all | 2085047 | 53412.746 | 231.112 | 0.230 | 0.046 |
| rotation | 1.000 | ordinary | 2084463 | 36302.580 | 190.532 | -0.040 | -0.671 |
| rotation | 1.000 | all | 2085047 | 53664.248 | 231.655 | 0.004 | -0.424 |
| rotation | 0.500 | ordinary | 2084463 | 36160.115 | 190.158 | -0.004 | -0.276 |
| rotation | 0.500 | all | 2085047 | 53528.797 | 231.363 | 0.014 | -0.171 |
| runway_sequence | 1.000 | ordinary | 2084463 | 36330.558 | 190.606 | -0.117 | -0.748 |
| runway_sequence | 1.000 | all | 2085047 | 53640.762 | 231.605 | 0.048 | -0.381 |
| runway_sequence | 0.500 | ordinary | 2084463 | 36160.519 | 190.159 | -0.005 | -0.277 |
| runway_sequence | 0.500 | all | 2085047 | 53502.426 | 231.306 | 0.063 | -0.122 |
| service_history | 1.000 | ordinary | 2084463 | 36278.460 | 190.469 | 0.026 | -0.604 |
| service_history | 1.000 | all | 2085047 | 53629.290 | 231.580 | 0.069 | -0.359 |
| service_history | 0.500 | ordinary | 2084463 | 36136.943 | 190.097 | 0.060 | -0.212 |
| service_history | 0.500 | all | 2085047 | 53499.374 | 231.299 | 0.069 | -0.116 |
| trace_queue | 1.000 | ordinary | 2084463 | 36164.473 | 190.170 | 0.340 | -0.288 |
| trace_queue | 1.000 | all | 2085047 | 53526.597 | 231.358 | 0.261 | -0.167 |
| trace_queue | 0.500 | ordinary | 2084463 | 36044.855 | 189.855 | 0.314 | 0.044 |
| trace_queue | 0.500 | all | 2085047 | 53413.972 | 231.115 | 0.228 | 0.044 |
| trace_state | 1.000 | ordinary | 2084463 | 36264.877 | 190.433 | 0.064 | -0.566 |
| trace_state | 1.000 | all | 2085047 | 53668.924 | 231.666 | -0.005 | -0.433 |
| trace_state | 0.500 | ordinary | 2084463 | 36139.511 | 190.104 | 0.053 | -0.219 |
| trace_state | 0.500 | all | 2085047 | 53529.443 | 231.364 | 0.012 | -0.172 |

## Feature families

- **airline_queue** (28 features): 28 features: F-predicted active taxi intervals grouped by airport×airline and airport×airline×stand-prefix. This tests airline/handler concurrency, distinct from scheduled bank size and airport/runway queue totals.
- **arrival_ground** (44 features): 44 features: arrivals with landing≤query<in-block at target T−F and T, by airport/physical runway/stand-prefix/exact stand. Counts, heavy share, mean elapsed/remaining taxi-in and total taxi-in; airport/area incoming-minus-outgoing occupancy. Actual arrival block is allowed; zero/negative or >4 h arrival-taxi intervals are excluded. This is concurrent inbound ground occupancy, not fixed-window arrival pressure.
- **banks** (58 features): 58 features: same-airline, airport and airline×runway schedule clusters ±15/30/60 min, before/after counts, heavy shares, other movements’ mean takeoff−schedule delay, schedule spacing and winter-bank interaction. Full observed takeoff context in a schedule-defined cohort is intentional.
- **banks_structure** (49 features): 49-feature ablation of banks: removes all other movements’ takeoff-delay means, retaining schedule-only cluster/count/spacing/heavy/winter information.
- **nmstate** (108 features): 108 features: strictly preceding 1/3 h T−AOBT/EOBT/IOBT/LOBT state by airport/airline/runway; mean/SD/count/fraction above 900 s; own-minus-recent gap contrasts. Gap metrics clipped to [−3600,7200] s. This is neighbor NM timing state, not a re-addition of own timing gaps.
- **ops** (88 features): 88 features: strictly preceding 1/3 h takeoff−schedule and arrival in-block−schedule state at takeoff and predicted pushback. Airline, airport and stand-prefix (handler proxy) means/SD/late fractions/counts, plus airline minus airport contrasts. Delays clipped to [−7200,21600] s.
- **ops_airline** (40 features): 40-feature ablation of ops: airline state and airline-minus-airport contrasts only; removes raw airport and stand-prefix proxy state.
- **queue** (42 features): 42 features: active T−F intervals at own estimated pushback/midpoint/takeoff, airport/runway/stand-prefix groups; occupancy, heavy share, mean F, mean age, earlier-pushback/later-takeoff count, cleared aircraft, inflow, winter occupancy. Exact supplied F is used (no taxi-duration clipping).
- **queue_position** (18 features): 18-feature ablation of queue: estimated occupancy, position, cleared-ahead, inflow and net growth only; removes means/ages/heavy fractions and winter interactions.
- **rotation** (17 features): 17 features: hex, fallback normalized registration; previous observed takeoff/delay at any sampled airport and locally, departures observed today. ADS-B previous landing matched to same-aircraft-type arrival within 120 s, rejecting near ties (<15 s separation); inbound schedule delay/taxi-in, scheduled turn and stand/operator agreement. These are inferred links, not a provided arrival-tail registry.
- **runway_sequence** (32 features): 32 features: prior movement arrival/dep and wake sequence, consecutive arrival/dep streaks, phase changes, headways conditioned on prior arrival/heavy, heavy spacing and arrivals/heavies during predicted taxi. Airport and physical runway (opposite runway ends normalized); strict prior timestamps exclude self.
- **service_history** (32 features): 32 features: strictly previous recurring-flight takeoff−schedule and T−AOBT state over 1/3/7/28 days, queried at target T−F. No actual departure taxi/block values. Flight number is a service key, not tail identity.
- **trace_queue** (39 features): 39 features: neighbor pushback estimated from high-confidence ADS-B taxi_left_st (30–7200 s, uncertainty≤60 s, ≥5 points), otherwise F. Queries stay at target T−F and T. Airport/runway/stand-prefix occupancy, ages, heavies, observed-trace shares/discrepancy and contrasts against the F-only queue.
- **trace_state** (72 features): 72 features: strictly preceding high-confidence external ADS-B taxi_left_st−F proxy disagreement, clipped ±1800 s, over 15 min/1 h/3 h by airport/airline/runway at takeoff and predicted pushback. Counts, means, SD and >900 s fractions. Own event excluded. No official departure block/label is used; these are external trace proxy discrepancies.

## Per-airport results

Each row pairs ordinary and all-row metrics for the same family/shrink/airport. All-row gains can differ because rare extreme labels dominate squared error. Full row counts and MSE are in scores.csv.

| family | shrink | airport | ordinary_rmse | ordinary_gain_pct | all_rmse | all_gain_pct |
|---|---|---|---|---|---|---|
| F | 0.000 | EDDF | 110.902 | nan | 110.902 | nan |
| F | 0.000 | EDDM | 94.310 | nan | 94.310 | nan |
| F | 0.000 | EGLL | 196.755 | nan | 203.962 | nan |
| F | 0.000 | EHAM | 93.555 | nan | 96.936 | nan |
| F | 0.000 | LEBL | 150.290 | nan | 150.290 | nan |
| F | 0.000 | LEMD | 140.489 | nan | 140.489 | nan |
| F | 0.000 | LFPG | 218.362 | nan | 303.559 | nan |
| F | 0.000 | LIRF | 386.279 | nan | 500.031 | nan |
| F | 0.000 | LSZH | 84.216 | nan | 257.534 | nan |
| F | 0.000 | LTFM | 233.436 | nan | 237.174 | nan |
| airline_queue | 1.000 | EDDF | 110.948 | 0.017 | 110.948 | 0.017 |
| airline_queue | 1.000 | EDDM | 94.328 | 0.007 | 94.328 | 0.007 |
| airline_queue | 1.000 | EGLL | 196.783 | 0.073 | 203.994 | 0.073 |
| airline_queue | 1.000 | EHAM | 93.585 | -0.089 | 96.963 | -0.082 |
| airline_queue | 1.000 | LEBL | 150.213 | 0.202 | 150.213 | 0.202 |
| airline_queue | 1.000 | LEMD | 140.419 | 0.213 | 140.419 | 0.213 |
| airline_queue | 1.000 | LFPG | 218.629 | -0.038 | 303.745 | -0.015 |
| airline_queue | 1.000 | LIRF | 386.609 | 0.003 | 500.151 | 0.011 |
| airline_queue | 1.000 | LSZH | 84.297 | -0.047 | 257.550 | 0.008 |
| airline_queue | 1.000 | LTFM | 236.321 | 0.106 | 240.146 | 0.121 |
| airline_queue | 0.500 | EDDF | 110.903 | 0.027 | 110.903 | 0.027 |
| airline_queue | 0.500 | EDDM | 94.285 | 0.056 | 94.285 | 0.056 |
| airline_queue | 0.500 | EGLL | 196.699 | 0.103 | 203.910 | 0.099 |
| airline_queue | 0.500 | EHAM | 93.540 | -0.019 | 96.921 | -0.017 |
| airline_queue | 0.500 | LEBL | 150.216 | 0.134 | 150.216 | 0.134 |
| airline_queue | 0.500 | LEMD | 140.416 | 0.131 | 140.416 | 0.131 |
| airline_queue | 0.500 | LFPG | 218.427 | 0.031 | 303.602 | 0.019 |
| airline_queue | 0.500 | LIRF | 386.386 | 0.020 | 500.046 | 0.017 |
| airline_queue | 0.500 | LSZH | 84.244 | -0.028 | 257.538 | 0.003 |
| airline_queue | 0.500 | LTFM | 234.539 | 0.184 | 238.325 | 0.187 |
| arrival_ground | 1.000 | EDDF | 110.753 | 0.368 | 110.753 | 0.368 |
| arrival_ground | 1.000 | EDDM | 94.382 | -0.107 | 94.382 | -0.107 |
| arrival_ground | 1.000 | EGLL | 195.719 | 1.151 | 202.937 | 1.106 |
| arrival_ground | 1.000 | EHAM | 93.587 | -0.092 | 96.960 | -0.075 |
| arrival_ground | 1.000 | LEBL | 150.286 | 0.105 | 150.286 | 0.105 |
| arrival_ground | 1.000 | LEMD | 140.480 | 0.126 | 140.480 | 0.126 |
| arrival_ground | 1.000 | LFPG | 218.265 | 0.295 | 303.466 | 0.168 |
| arrival_ground | 1.000 | LIRF | 386.483 | 0.068 | 500.149 | 0.011 |
| arrival_ground | 1.000 | LSZH | 84.202 | 0.178 | 257.534 | 0.020 |
| arrival_ground | 1.000 | LTFM | 235.388 | 0.894 | 239.103 | 0.986 |
| arrival_ground | 0.500 | EDDF | 110.776 | 0.256 | 110.776 | 0.256 |
| arrival_ground | 0.500 | EDDM | 94.321 | -0.020 | 94.321 | -0.020 |
| arrival_ground | 0.500 | EGLL | 195.987 | 0.825 | 203.208 | 0.785 |
| arrival_ground | 0.500 | EHAM | 93.537 | -0.011 | 96.915 | -0.004 |
| arrival_ground | 0.500 | LEBL | 150.273 | 0.058 | 150.273 | 0.058 |
| arrival_ground | 0.500 | LEMD | 140.460 | 0.068 | 140.460 | 0.068 |
| arrival_ground | 0.500 | LFPG | 218.230 | 0.212 | 303.452 | 0.118 |
| arrival_ground | 0.500 | LIRF | 386.321 | 0.054 | 500.040 | 0.019 |
| arrival_ground | 0.500 | LSZH | 84.197 | 0.083 | 257.530 | 0.009 |
| arrival_ground | 0.500 | LTFM | 234.140 | 0.524 | 237.871 | 0.568 |
| banks | 1.000 | EDDF | 111.083 | -0.228 | 111.083 | -0.228 |
| banks | 1.000 | EDDM | 94.464 | -0.282 | 94.464 | -0.282 |
| banks | 1.000 | EGLL | 197.226 | -0.377 | 204.492 | -0.416 |
| banks | 1.000 | EHAM | 93.648 | -0.224 | 97.039 | -0.238 |
| banks | 1.000 | LEBL | 150.406 | -0.055 | 150.406 | -0.055 |
| banks | 1.000 | LEMD | 140.573 | -0.006 | 140.573 | -0.006 |
| banks | 1.000 | LFPG | 218.757 | -0.155 | 303.826 | -0.068 |
| banks | 1.000 | LIRF | 386.838 | -0.116 | 500.147 | 0.012 |
| banks | 1.000 | LSZH | 84.346 | -0.165 | 257.580 | -0.015 |
| banks | 1.000 | LTFM | 240.548 | -3.499 | 244.671 | -3.679 |
| banks | 0.500 | EDDF | 110.963 | -0.081 | 110.963 | -0.081 |
| banks | 0.500 | EDDM | 94.345 | -0.071 | 94.345 | -0.071 |
| banks | 0.500 | EGLL | 196.948 | -0.150 | 204.186 | -0.171 |
| banks | 0.500 | EHAM | 93.556 | -0.052 | 96.943 | -0.063 |
| banks | 0.500 | LEBL | 150.333 | -0.022 | 150.333 | -0.022 |
| banks | 0.500 | LEMD | 140.509 | -0.001 | 140.509 | -0.001 |
| banks | 0.500 | LFPG | 218.480 | -0.018 | 303.636 | -0.003 |
| banks | 0.500 | LIRF | 386.485 | -0.031 | 500.018 | 0.028 |
| banks | 0.500 | LSZH | 84.259 | -0.064 | 257.550 | -0.006 |
| banks | 0.500 | LTFM | 236.543 | -1.529 | 240.479 | -1.625 |
| banks_structure | 1.000 | EDDF | 111.075 | -0.212 | 111.075 | -0.212 |
| banks_structure | 1.000 | EDDM | 94.425 | -0.199 | 94.425 | -0.199 |
| banks_structure | 1.000 | EGLL | 196.952 | -0.099 | 204.200 | -0.129 |
| banks_structure | 1.000 | EHAM | 93.606 | -0.134 | 96.999 | -0.156 |
| banks_structure | 1.000 | LEBL | 150.373 | -0.011 | 150.373 | -0.011 |
| banks_structure | 1.000 | LEMD | 140.597 | -0.039 | 140.597 | -0.039 |
| banks_structure | 1.000 | LFPG | 218.752 | -0.151 | 303.827 | -0.069 |
| banks_structure | 1.000 | LIRF | 386.789 | -0.090 | 500.229 | -0.020 |
| banks_structure | 1.000 | LSZH | 84.306 | -0.068 | 257.573 | -0.010 |
| banks_structure | 1.000 | LTFM | 237.045 | -0.506 | 240.910 | -0.516 |
| banks_structure | 0.500 | EDDF | 110.968 | -0.091 | 110.968 | -0.091 |
| banks_structure | 0.500 | EDDM | 94.346 | -0.073 | 94.346 | -0.073 |
| banks_structure | 0.500 | EGLL | 196.833 | -0.033 | 204.061 | -0.049 |
| banks_structure | 0.500 | EHAM | 93.550 | -0.040 | 96.938 | -0.052 |
| banks_structure | 0.500 | LEBL | 150.322 | -0.007 | 150.322 | -0.007 |
| banks_structure | 0.500 | LEMD | 140.523 | -0.021 | 140.523 | -0.021 |
| banks_structure | 0.500 | LFPG | 218.517 | -0.051 | 303.664 | -0.022 |
| banks_structure | 0.500 | LIRF | 386.469 | -0.023 | 500.066 | 0.009 |
| banks_structure | 0.500 | LSZH | 84.243 | -0.027 | 257.548 | -0.004 |
| banks_structure | 0.500 | LTFM | 234.959 | -0.174 | 238.765 | -0.181 |
| control | 1.000 | EDDF | 110.957 | 0.000 | 110.957 | 0.000 |
| control | 1.000 | EDDM | 94.331 | 0.000 | 94.331 | 0.000 |
| control | 1.000 | EGLL | 196.855 | 0.000 | 204.068 | 0.000 |
| control | 1.000 | EHAM | 93.544 | 0.000 | 96.924 | 0.000 |
| control | 1.000 | LEBL | 150.365 | 0.000 | 150.365 | 0.000 |
| control | 1.000 | LEMD | 140.569 | 0.000 | 140.569 | 0.000 |
| control | 1.000 | LFPG | 218.588 | 0.000 | 303.722 | 0.000 |
| control | 1.000 | LIRF | 386.614 | 0.000 | 500.178 | 0.000 |
| control | 1.000 | LSZH | 84.277 | 0.000 | 257.560 | 0.000 |
| control | 1.000 | LTFM | 236.447 | 0.000 | 240.291 | 0.000 |
| control | 0.500 | EDDF | 110.918 | 0.000 | 110.918 | 0.000 |
| control | 0.500 | EDDM | 94.311 | 0.000 | 94.311 | 0.000 |
| control | 0.500 | EGLL | 196.801 | 0.000 | 204.011 | 0.000 |
| control | 0.500 | EHAM | 93.532 | 0.000 | 96.913 | 0.000 |
| control | 0.500 | LEBL | 150.317 | 0.000 | 150.317 | 0.000 |
| control | 0.500 | LEMD | 140.508 | 0.000 | 140.508 | 0.000 |
| control | 0.500 | LFPG | 218.461 | 0.000 | 303.630 | 0.000 |
| control | 0.500 | LIRF | 386.426 | 0.000 | 500.088 | 0.000 |
| control | 0.500 | LSZH | 84.232 | 0.000 | 257.543 | 0.000 |
| control | 0.500 | LTFM | 234.755 | 0.000 | 238.549 | 0.000 |
| nmstate | 1.000 | EDDF | 110.936 | 0.038 | 110.936 | 0.038 |
| nmstate | 1.000 | EDDM | 94.383 | -0.109 | 94.383 | -0.109 |
| nmstate | 1.000 | EGLL | 197.117 | -0.266 | 204.133 | -0.063 |
| nmstate | 1.000 | EHAM | 93.851 | -0.659 | 97.221 | -0.613 |
| nmstate | 1.000 | LEBL | 150.310 | 0.073 | 150.310 | 0.073 |
| nmstate | 1.000 | LEMD | 140.448 | 0.171 | 140.448 | 0.171 |
| nmstate | 1.000 | LFPG | 218.616 | -0.026 | 303.663 | 0.039 |
| nmstate | 1.000 | LIRF | 386.278 | 0.174 | 500.248 | -0.028 |
| nmstate | 1.000 | LSZH | 84.287 | -0.023 | 257.571 | -0.009 |
| nmstate | 1.000 | LTFM | 240.561 | -3.511 | 244.852 | -3.833 |
| nmstate | 0.500 | EDDF | 110.892 | 0.047 | 110.892 | 0.047 |
| nmstate | 0.500 | EDDM | 94.302 | 0.021 | 94.302 | 0.021 |
| nmstate | 0.500 | EGLL | 196.826 | -0.026 | 203.939 | 0.070 |
| nmstate | 0.500 | EHAM | 93.639 | -0.230 | 97.016 | -0.214 |
| nmstate | 0.500 | LEBL | 150.266 | 0.068 | 150.266 | 0.068 |
| nmstate | 0.500 | LEMD | 140.449 | 0.085 | 140.449 | 0.085 |
| nmstate | 0.500 | LFPG | 218.393 | 0.062 | 303.542 | 0.058 |
| nmstate | 0.500 | LIRF | 386.184 | 0.125 | 500.051 | 0.015 |
| nmstate | 0.500 | LSZH | 84.230 | 0.006 | 257.546 | -0.003 |
| nmstate | 0.500 | LTFM | 236.292 | -1.313 | 240.314 | -1.485 |
| ops | 1.000 | EDDF | 111.056 | -0.178 | 111.056 | -0.178 |
| ops | 1.000 | EDDM | 94.424 | -0.196 | 94.424 | -0.196 |
| ops | 1.000 | EGLL | 197.065 | -0.213 | 204.242 | -0.170 |
| ops | 1.000 | EHAM | 93.675 | -0.280 | 97.063 | -0.287 |
| ops | 1.000 | LEBL | 150.393 | -0.038 | 150.393 | -0.038 |
| ops | 1.000 | LEMD | 140.579 | -0.014 | 140.579 | -0.014 |
| ops | 1.000 | LFPG | 218.540 | 0.043 | 303.649 | 0.048 |
| ops | 1.000 | LIRF | 387.334 | -0.373 | 500.216 | -0.015 |
| ops | 1.000 | LSZH | 84.276 | 0.002 | 257.545 | 0.012 |
| ops | 1.000 | LTFM | 239.348 | -2.469 | 243.416 | -2.618 |
| ops | 0.500 | EDDF | 110.950 | -0.059 | 110.950 | -0.059 |
| ops | 0.500 | EDDM | 94.337 | -0.054 | 94.337 | -0.054 |
| ops | 0.500 | EGLL | 196.860 | -0.060 | 204.054 | -0.042 |
| ops | 0.500 | EHAM | 93.566 | -0.075 | 96.953 | -0.083 |
| ops | 0.500 | LEBL | 150.316 | 0.001 | 150.316 | 0.001 |
| ops | 0.500 | LEMD | 140.515 | -0.010 | 140.515 | -0.010 |
| ops | 0.500 | LFPG | 218.370 | 0.083 | 303.545 | 0.056 |
| ops | 0.500 | LIRF | 386.687 | -0.135 | 500.019 | 0.027 |
| ops | 0.500 | LSZH | 84.234 | -0.005 | 257.536 | 0.005 |
| ops | 0.500 | LTFM | 235.930 | -1.003 | 239.839 | -1.085 |
| ops_airline | 1.000 | EDDF | 111.051 | -0.169 | 111.051 | -0.169 |
| ops_airline | 1.000 | EDDM | 94.358 | -0.056 | 94.358 | -0.056 |
| ops_airline | 1.000 | EGLL | 197.040 | -0.188 | 204.260 | -0.188 |
| ops_airline | 1.000 | EHAM | 93.638 | -0.201 | 97.022 | -0.204 |
| ops_airline | 1.000 | LEBL | 150.363 | 0.003 | 150.363 | 0.003 |
| ops_airline | 1.000 | LEMD | 140.557 | 0.017 | 140.557 | 0.017 |
| ops_airline | 1.000 | LFPG | 218.664 | -0.070 | 303.775 | -0.035 |
| ops_airline | 1.000 | LIRF | 387.463 | -0.439 | 500.611 | -0.173 |
| ops_airline | 1.000 | LSZH | 84.323 | -0.109 | 257.571 | -0.008 |
| ops_airline | 1.000 | LTFM | 238.420 | -1.676 | 242.342 | -1.714 |
| ops_airline | 0.500 | EDDF | 110.958 | -0.072 | 110.958 | -0.072 |
| ops_airline | 0.500 | EDDM | 94.307 | 0.009 | 94.307 | 0.009 |
| ops_airline | 0.500 | EGLL | 196.858 | -0.058 | 204.072 | -0.060 |
| ops_airline | 0.500 | EHAM | 93.558 | -0.057 | 96.942 | -0.062 |
| ops_airline | 0.500 | LEBL | 150.314 | 0.003 | 150.314 | 0.003 |
| ops_airline | 0.500 | LEMD | 140.507 | 0.002 | 140.507 | 0.002 |
| ops_airline | 0.500 | LFPG | 218.457 | 0.004 | 303.626 | 0.003 |
| ops_airline | 0.500 | LIRF | 386.808 | -0.198 | 500.268 | -0.072 |
| ops_airline | 0.500 | LSZH | 84.262 | -0.070 | 257.550 | -0.006 |
| ops_airline | 0.500 | LTFM | 235.495 | -0.631 | 239.331 | -0.657 |
| queue | 1.000 | EDDF | 110.795 | 0.291 | 110.795 | 0.291 |
| queue | 1.000 | EDDM | 94.289 | 0.089 | 94.289 | 0.089 |
| queue | 1.000 | EGLL | 196.606 | 0.252 | 203.771 | 0.292 |
| queue | 1.000 | EHAM | 93.633 | -0.190 | 96.959 | -0.072 |
| queue | 1.000 | LEBL | 149.746 | 0.821 | 149.746 | 0.821 |
| queue | 1.000 | LEMD | 140.035 | 0.758 | 140.035 | 0.758 |
| queue | 1.000 | LFPG | 218.996 | -0.375 | 303.860 | -0.091 |
| queue | 1.000 | LIRF | 386.887 | -0.141 | 499.632 | 0.218 |
| queue | 1.000 | LSZH | 84.135 | 0.337 | 257.505 | 0.043 |
| queue | 1.000 | LTFM | 235.964 | 0.408 | 239.661 | 0.523 |
| queue | 0.500 | EDDF | 110.786 | 0.238 | 110.786 | 0.238 |
| queue | 0.500 | EDDM | 94.244 | 0.144 | 94.244 | 0.144 |
| queue | 0.500 | EGLL | 196.530 | 0.275 | 203.720 | 0.285 |
| queue | 0.500 | EHAM | 93.549 | -0.037 | 96.904 | 0.018 |
| queue | 0.500 | LEBL | 149.890 | 0.567 | 149.890 | 0.567 |
| queue | 0.500 | LEMD | 140.171 | 0.480 | 140.171 | 0.480 |
| queue | 0.500 | LFPG | 218.511 | -0.046 | 303.585 | 0.030 |
| queue | 0.500 | LIRF | 386.436 | -0.005 | 499.692 | 0.158 |
| queue | 0.500 | LSZH | 84.152 | 0.190 | 257.512 | 0.024 |
| queue | 0.500 | LTFM | 233.925 | 0.706 | 237.652 | 0.751 |
| queue_position | 1.000 | EDDF | 110.960 | -0.005 | 110.960 | -0.005 |
| queue_position | 1.000 | EDDM | 94.230 | 0.215 | 94.230 | 0.215 |
| queue_position | 1.000 | EGLL | 196.793 | 0.063 | 203.922 | 0.144 |
| queue_position | 1.000 | EHAM | 93.620 | -0.163 | 96.927 | -0.007 |
| queue_position | 1.000 | LEBL | 150.032 | 0.443 | 150.032 | 0.443 |
| queue_position | 1.000 | LEMD | 140.285 | 0.404 | 140.285 | 0.404 |
| queue_position | 1.000 | LFPG | 218.635 | -0.043 | 303.614 | 0.071 |
| queue_position | 1.000 | LIRF | 387.525 | -0.472 | 500.129 | 0.020 |
| queue_position | 1.000 | LSZH | 84.253 | 0.058 | 257.552 | 0.006 |
| queue_position | 1.000 | LTFM | 234.642 | 1.521 | 238.350 | 1.609 |
| queue_position | 0.500 | EDDF | 110.887 | 0.056 | 110.887 | 0.056 |
| queue_position | 0.500 | EDDM | 94.215 | 0.205 | 94.215 | 0.205 |
| queue_position | 0.500 | EGLL | 196.641 | 0.163 | 203.812 | 0.195 |
| queue_position | 0.500 | EHAM | 93.541 | -0.019 | 96.886 | 0.055 |
| queue_position | 0.500 | LEBL | 150.105 | 0.281 | 150.105 | 0.281 |
| queue_position | 0.500 | LEMD | 140.342 | 0.237 | 140.342 | 0.237 |
| queue_position | 0.500 | LFPG | 218.398 | 0.057 | 303.511 | 0.079 |
| queue_position | 0.500 | LIRF | 386.735 | -0.160 | 499.927 | 0.064 |
| queue_position | 0.500 | LSZH | 84.218 | 0.035 | 257.538 | 0.004 |
| queue_position | 0.500 | LTFM | 233.533 | 1.039 | 237.263 | 1.075 |
| rotation | 1.000 | EDDF | 111.001 | -0.079 | 111.001 | -0.079 |
| rotation | 1.000 | EDDM | 94.429 | -0.207 | 94.429 | -0.207 |
| rotation | 1.000 | EGLL | 196.898 | -0.044 | 204.118 | -0.049 |
| rotation | 1.000 | EHAM | 93.534 | 0.020 | 96.879 | 0.093 |
| rotation | 1.000 | LEBL | 150.396 | -0.041 | 150.396 | -0.041 |
| rotation | 1.000 | LEMD | 140.555 | 0.019 | 140.555 | 0.019 |
| rotation | 1.000 | LFPG | 218.517 | 0.065 | 303.669 | 0.035 |
| rotation | 1.000 | LIRF | 386.902 | -0.149 | 500.195 | -0.007 |
| rotation | 1.000 | LSZH | 84.362 | -0.201 | 257.580 | -0.015 |
| rotation | 1.000 | LTFM | 236.374 | 0.062 | 240.216 | 0.062 |
| rotation | 0.500 | EDDF | 110.925 | -0.013 | 110.925 | -0.013 |
| rotation | 0.500 | EDDM | 94.343 | -0.066 | 94.343 | -0.066 |
| rotation | 0.500 | EGLL | 196.789 | 0.012 | 204.003 | 0.007 |
| rotation | 0.500 | EHAM | 93.506 | 0.055 | 96.870 | 0.088 |
| rotation | 0.500 | LEBL | 150.320 | -0.005 | 150.320 | -0.005 |
| rotation | 0.500 | LEMD | 140.477 | 0.044 | 140.477 | 0.044 |
| rotation | 0.500 | LFPG | 218.424 | 0.033 | 303.603 | 0.018 |
| rotation | 0.500 | LIRF | 386.522 | -0.050 | 500.054 | 0.014 |
| rotation | 0.500 | LSZH | 84.268 | -0.085 | 257.550 | -0.006 |
| rotation | 0.500 | LTFM | 234.731 | 0.020 | 238.524 | 0.021 |
| runway_sequence | 1.000 | EDDF | 111.045 | -0.159 | 111.045 | -0.159 |
| runway_sequence | 1.000 | EDDM | 94.298 | 0.070 | 94.298 | 0.070 |
| runway_sequence | 1.000 | EGLL | 197.038 | -0.186 | 204.177 | -0.107 |
| runway_sequence | 1.000 | EHAM | 93.643 | -0.213 | 96.997 | -0.152 |
| runway_sequence | 1.000 | LEBL | 150.320 | 0.060 | 150.320 | 0.060 |
| runway_sequence | 1.000 | LEMD | 140.509 | 0.085 | 140.509 | 0.085 |
| runway_sequence | 1.000 | LFPG | 218.444 | 0.131 | 303.579 | 0.094 |
| runway_sequence | 1.000 | LIRF | 387.435 | -0.425 | 499.992 | 0.074 |
| runway_sequence | 1.000 | LSZH | 84.241 | 0.084 | 257.532 | 0.022 |
| runway_sequence | 1.000 | LTFM | 236.318 | 0.109 | 240.195 | 0.080 |
| runway_sequence | 0.500 | EDDF | 110.946 | -0.051 | 110.946 | -0.051 |
| runway_sequence | 0.500 | EDDM | 94.283 | 0.060 | 94.283 | 0.060 |
| runway_sequence | 0.500 | EGLL | 196.825 | -0.024 | 203.999 | 0.011 |
| runway_sequence | 0.500 | EHAM | 93.565 | -0.072 | 96.934 | -0.044 |
| runway_sequence | 0.500 | LEBL | 150.294 | 0.030 | 150.294 | 0.030 |
| runway_sequence | 0.500 | LEMD | 140.475 | 0.047 | 140.475 | 0.047 |
| runway_sequence | 0.500 | LFPG | 218.322 | 0.127 | 303.509 | 0.080 |
| runway_sequence | 0.500 | LIRF | 386.788 | -0.188 | 499.941 | 0.059 |
| runway_sequence | 0.500 | LSZH | 84.216 | 0.038 | 257.529 | 0.011 |
| runway_sequence | 0.500 | LTFM | 234.543 | 0.180 | 238.355 | 0.162 |
| service_history | 1.000 | EDDF | 110.914 | 0.077 | 110.914 | 0.077 |
| service_history | 1.000 | EDDM | 94.329 | 0.005 | 94.329 | 0.005 |
| service_history | 1.000 | EGLL | 197.014 | -0.162 | 204.226 | -0.154 |
| service_history | 1.000 | EHAM | 93.576 | -0.070 | 96.950 | -0.055 |
| service_history | 1.000 | LEBL | 150.378 | -0.018 | 150.378 | -0.018 |
| service_history | 1.000 | LEMD | 140.554 | 0.021 | 140.554 | 0.021 |
| service_history | 1.000 | LFPG | 218.458 | 0.118 | 303.602 | 0.079 |
| service_history | 1.000 | LIRF | 386.934 | -0.165 | 500.124 | 0.022 |
| service_history | 1.000 | LSZH | 84.329 | -0.124 | 257.589 | -0.022 |
| service_history | 1.000 | LTFM | 235.973 | 0.401 | 239.777 | 0.428 |
| service_history | 0.500 | EDDF | 110.886 | 0.057 | 110.886 | 0.057 |
| service_history | 0.500 | EDDM | 94.302 | 0.019 | 94.302 | 0.019 |
| service_history | 0.500 | EGLL | 196.845 | -0.045 | 204.056 | -0.044 |
| service_history | 0.500 | EHAM | 93.534 | -0.004 | 96.912 | 0.001 |
| service_history | 0.500 | LEBL | 150.320 | -0.005 | 150.320 | -0.005 |
| service_history | 0.500 | LEMD | 140.501 | 0.010 | 140.501 | 0.010 |
| service_history | 0.500 | LFPG | 218.366 | 0.087 | 303.548 | 0.054 |
| service_history | 0.500 | LIRF | 386.525 | -0.051 | 499.997 | 0.036 |
| service_history | 0.500 | LSZH | 84.260 | -0.065 | 257.557 | -0.011 |
| service_history | 0.500 | LTFM | 234.363 | 0.334 | 238.139 | 0.343 |
| trace_queue | 1.000 | EDDF | 110.801 | 0.281 | 110.801 | 0.281 |
| trace_queue | 1.000 | EDDM | 94.141 | 0.402 | 94.141 | 0.402 |
| trace_queue | 1.000 | EGLL | 196.284 | 0.579 | 203.505 | 0.551 |
| trace_queue | 1.000 | EHAM | 93.567 | -0.049 | 96.948 | -0.051 |
| trace_queue | 1.000 | LEBL | 149.864 | 0.665 | 149.864 | 0.665 |
| trace_queue | 1.000 | LEMD | 140.164 | 0.576 | 140.164 | 0.576 |
| trace_queue | 1.000 | LFPG | 218.711 | -0.113 | 303.779 | -0.038 |
| trace_queue | 1.000 | LIRF | 386.569 | 0.023 | 500.121 | 0.023 |
| trace_queue | 1.000 | LSZH | 84.202 | 0.178 | 257.530 | 0.023 |
| trace_queue | 1.000 | LTFM | 235.319 | 0.952 | 238.993 | 1.077 |
| trace_queue | 0.500 | EDDF | 110.807 | 0.200 | 110.807 | 0.200 |
| trace_queue | 0.500 | EDDM | 94.172 | 0.296 | 94.172 | 0.296 |
| trace_queue | 0.500 | EGLL | 196.386 | 0.421 | 203.604 | 0.398 |
| trace_queue | 0.500 | EHAM | 93.522 | 0.021 | 96.904 | 0.017 |
| trace_queue | 0.500 | LEBL | 149.985 | 0.441 | 149.985 | 0.441 |
| trace_queue | 0.500 | LEMD | 140.263 | 0.349 | 140.263 | 0.349 |
| trace_queue | 0.500 | LFPG | 218.407 | 0.049 | 303.576 | 0.036 |
| trace_queue | 0.500 | LIRF | 386.313 | 0.058 | 499.987 | 0.040 |
| trace_queue | 0.500 | LSZH | 84.189 | 0.103 | 257.526 | 0.013 |
| trace_queue | 0.500 | LTFM | 233.705 | 0.892 | 237.420 | 0.944 |
| trace_state | 1.000 | EDDF | 111.037 | -0.144 | 111.037 | -0.144 |
| trace_state | 1.000 | EDDM | 94.261 | 0.149 | 94.261 | 0.149 |
| trace_state | 1.000 | EGLL | 196.889 | -0.035 | 204.097 | -0.028 |
| trace_state | 1.000 | EHAM | 93.629 | -0.183 | 97.021 | -0.201 |
| trace_state | 1.000 | LEBL | 150.374 | -0.012 | 150.374 | -0.012 |
| trace_state | 1.000 | LEMD | 140.542 | 0.038 | 140.542 | 0.038 |
| trace_state | 1.000 | LFPG | 218.562 | 0.023 | 303.699 | 0.015 |
| trace_state | 1.000 | LIRF | 386.450 | 0.085 | 500.403 | -0.090 |
| trace_state | 1.000 | LSZH | 84.286 | -0.022 | 257.553 | 0.006 |
| trace_state | 1.000 | LTFM | 236.189 | 0.218 | 240.021 | 0.224 |
| trace_state | 0.500 | EDDF | 110.950 | -0.058 | 110.950 | -0.058 |
| trace_state | 0.500 | EDDM | 94.269 | 0.091 | 94.269 | 0.091 |
| trace_state | 0.500 | EGLL | 196.746 | 0.056 | 203.956 | 0.054 |
| trace_state | 0.500 | EHAM | 93.557 | -0.055 | 96.945 | -0.066 |
| trace_state | 0.500 | LEBL | 150.316 | 0.000 | 150.316 | 0.000 |
| trace_state | 0.500 | LEMD | 140.488 | 0.028 | 140.488 | 0.028 |
| trace_state | 0.500 | LFPG | 218.454 | 0.006 | 303.623 | 0.005 |
| trace_state | 0.500 | LIRF | 386.259 | 0.087 | 500.129 | -0.017 |
| trace_state | 0.500 | LSZH | 84.240 | -0.019 | 257.540 | 0.002 |
| trace_state | 0.500 | LTFM | 234.649 | 0.090 | 238.437 | 0.094 |

## Per-fold results

| family | shrink | fold | ordinary_rmse | ordinary_gain_pct | all_rmse | all_gain_pct |
|---|---|---|---|---|---|---|
| F | 0.000 | 1-7 | 217.599 | nan | 293.275 | nan |
| F | 0.000 | 2-8 | 210.026 | nan | 222.711 | nan |
| F | 0.000 | 3-9 | 179.403 | nan | 196.535 | nan |
| F | 0.000 | 4-10 | 178.430 | nan | 181.244 | nan |
| F | 0.000 | 5-11 | 163.869 | nan | 237.076 | nan |
| F | 0.000 | 6-12 | 186.019 | nan | 241.456 | nan |
| airline_queue | 1.000 | 1-7 | 218.179 | -0.156 | 293.641 | -0.083 |
| airline_queue | 1.000 | 2-8 | 211.449 | 0.140 | 224.146 | 0.143 |
| airline_queue | 1.000 | 3-9 | 179.429 | 0.076 | 196.564 | 0.066 |
| airline_queue | 1.000 | 4-10 | 178.871 | 0.139 | 181.674 | 0.137 |
| airline_queue | 1.000 | 5-11 | 164.192 | 0.139 | 237.299 | 0.076 |
| airline_queue | 1.000 | 6-12 | 186.439 | 0.012 | 241.739 | 0.020 |
| airline_queue | 0.500 | 1-7 | 217.789 | -0.022 | 293.383 | -0.011 |
| airline_queue | 0.500 | 2-8 | 210.631 | 0.130 | 223.327 | 0.125 |
| airline_queue | 0.500 | 3-9 | 179.368 | 0.070 | 196.505 | 0.060 |
| airline_queue | 0.500 | 4-10 | 178.543 | 0.120 | 181.353 | 0.117 |
| airline_queue | 0.500 | 5-11 | 163.935 | 0.131 | 237.121 | 0.068 |
| airline_queue | 0.500 | 6-12 | 186.137 | 0.066 | 241.526 | 0.045 |
| arrival_ground | 1.000 | 1-7 | 217.894 | 0.105 | 293.382 | 0.094 |
| arrival_ground | 1.000 | 2-8 | 210.833 | 0.721 | 223.418 | 0.791 |
| arrival_ground | 1.000 | 3-9 | 179.144 | 0.394 | 196.369 | 0.264 |
| arrival_ground | 1.000 | 4-10 | 178.662 | 0.373 | 181.476 | 0.355 |
| arrival_ground | 1.000 | 5-11 | 163.959 | 0.422 | 237.124 | 0.224 |
| arrival_ground | 1.000 | 6-12 | 185.995 | 0.487 | 241.507 | 0.211 |
| arrival_ground | 0.500 | 1-7 | 217.598 | 0.153 | 293.218 | 0.102 |
| arrival_ground | 0.500 | 2-8 | 210.336 | 0.410 | 222.975 | 0.440 |
| arrival_ground | 0.500 | 3-9 | 179.196 | 0.262 | 196.380 | 0.187 |
| arrival_ground | 0.500 | 4-10 | 178.440 | 0.235 | 181.255 | 0.225 |
| arrival_ground | 0.500 | 5-11 | 163.808 | 0.286 | 237.026 | 0.148 |
| arrival_ground | 0.500 | 6-12 | 185.918 | 0.300 | 241.412 | 0.140 |
| banks | 1.000 | 1-7 | 218.657 | -0.596 | 293.995 | -0.324 |
| banks | 1.000 | 2-8 | 214.747 | -2.999 | 227.577 | -2.937 |
| banks | 1.000 | 3-9 | 179.578 | -0.090 | 196.661 | -0.032 |
| banks | 1.000 | 4-10 | 179.395 | -0.446 | 182.174 | -0.414 |
| banks | 1.000 | 5-11 | 164.107 | 0.243 | 237.080 | 0.261 |
| banks | 1.000 | 6-12 | 186.819 | -0.396 | 242.106 | -0.284 |
| banks | 0.500 | 1-7 | 218.010 | -0.226 | 293.543 | -0.119 |
| banks | 0.500 | 2-8 | 212.168 | -1.333 | 224.933 | -1.316 |
| banks | 0.500 | 3-9 | 179.458 | -0.031 | 196.567 | -0.003 |
| banks | 0.500 | 4-10 | 178.814 | -0.184 | 181.609 | -0.166 |
| banks | 0.500 | 5-11 | 163.921 | 0.148 | 237.030 | 0.144 |
| banks | 0.500 | 6-12 | 186.300 | -0.110 | 241.687 | -0.088 |
| banks_structure | 1.000 | 1-7 | 218.563 | -0.509 | 293.898 | -0.258 |
| banks_structure | 1.000 | 2-8 | 211.775 | -0.168 | 224.481 | -0.155 |
| banks_structure | 1.000 | 3-9 | 179.594 | -0.107 | 196.759 | -0.132 |
| banks_structure | 1.000 | 4-10 | 179.195 | -0.222 | 181.966 | -0.184 |
| banks_structure | 1.000 | 5-11 | 164.075 | 0.282 | 237.114 | 0.232 |
| banks_structure | 1.000 | 6-12 | 186.606 | -0.167 | 241.977 | -0.177 |
| banks_structure | 0.500 | 1-7 | 217.994 | -0.211 | 293.518 | -0.102 |
| banks_structure | 0.500 | 2-8 | 210.828 | -0.057 | 223.526 | -0.052 |
| banks_structure | 0.500 | 3-9 | 179.454 | -0.026 | 196.605 | -0.042 |
| banks_structure | 0.500 | 4-10 | 178.734 | -0.094 | 181.525 | -0.072 |
| banks_structure | 0.500 | 5-11 | 163.911 | 0.160 | 237.051 | 0.126 |
| banks_structure | 0.500 | 6-12 | 186.234 | -0.039 | 241.654 | -0.060 |
| control | 1.000 | 1-7 | 218.009 | 0.000 | 293.520 | 0.000 |
| control | 1.000 | 2-8 | 211.597 | 0.000 | 224.307 | 0.000 |
| control | 1.000 | 3-9 | 179.498 | 0.000 | 196.629 | 0.000 |
| control | 1.000 | 4-10 | 178.996 | 0.000 | 181.798 | 0.000 |
| control | 1.000 | 5-11 | 164.306 | 0.000 | 237.390 | 0.000 |
| control | 1.000 | 6-12 | 186.450 | 0.000 | 241.763 | 0.000 |
| control | 0.500 | 1-7 | 217.765 | 0.000 | 293.368 | 0.000 |
| control | 0.500 | 2-8 | 210.768 | 0.000 | 223.467 | 0.000 |
| control | 0.500 | 3-9 | 179.431 | 0.000 | 196.564 | 0.000 |
| control | 0.500 | 4-10 | 178.650 | 0.000 | 181.459 | 0.000 |
| control | 0.500 | 5-11 | 164.043 | 0.000 | 237.201 | 0.000 |
| control | 0.500 | 6-12 | 186.198 | 0.000 | 241.581 | 0.000 |
| nmstate | 1.000 | 1-7 | 218.356 | -0.318 | 293.745 | -0.154 |
| nmstate | 1.000 | 2-8 | 215.982 | -4.187 | 228.999 | -4.227 |
| nmstate | 1.000 | 3-9 | 179.126 | 0.413 | 196.283 | 0.352 |
| nmstate | 1.000 | 4-10 | 178.814 | 0.204 | 181.628 | 0.188 |
| nmstate | 1.000 | 5-11 | 163.920 | 0.470 | 237.070 | 0.269 |
| nmstate | 1.000 | 6-12 | 186.149 | 0.323 | 241.664 | 0.082 |
| nmstate | 0.500 | 1-7 | 217.821 | -0.052 | 293.389 | -0.015 |
| nmstate | 0.500 | 2-8 | 212.554 | -1.702 | 225.422 | -1.757 |
| nmstate | 0.500 | 3-9 | 179.212 | 0.244 | 196.359 | 0.209 |
| nmstate | 0.500 | 4-10 | 178.505 | 0.162 | 181.319 | 0.154 |
| nmstate | 0.500 | 5-11 | 163.803 | 0.292 | 237.008 | 0.163 |
| nmstate | 0.500 | 6-12 | 185.980 | 0.235 | 241.477 | 0.087 |
| ops | 1.000 | 1-7 | 219.018 | -0.928 | 294.053 | -0.364 |
| ops | 1.000 | 2-8 | 214.036 | -2.319 | 226.855 | -2.285 |
| ops | 1.000 | 3-9 | 179.357 | 0.156 | 196.424 | 0.209 |
| ops | 1.000 | 4-10 | 179.289 | -0.327 | 182.062 | -0.290 |
| ops | 1.000 | 5-11 | 164.086 | 0.269 | 237.103 | 0.241 |
| ops | 1.000 | 6-12 | 186.469 | -0.021 | 241.695 | 0.056 |
| ops | 0.500 | 1-7 | 218.151 | -0.355 | 293.541 | -0.118 |
| ops | 0.500 | 2-8 | 211.797 | -0.978 | 224.558 | -0.978 |
| ops | 0.500 | 3-9 | 179.342 | 0.099 | 196.444 | 0.122 |
| ops | 0.500 | 4-10 | 178.750 | -0.112 | 181.544 | -0.094 |
| ops | 0.500 | 5-11 | 163.916 | 0.155 | 237.046 | 0.131 |
| ops | 0.500 | 6-12 | 186.144 | 0.058 | 241.497 | 0.070 |
| ops_airline | 1.000 | 1-7 | 218.948 | -0.863 | 294.110 | -0.402 |
| ops_airline | 1.000 | 2-8 | 212.906 | -1.241 | 225.635 | -1.188 |
| ops_airline | 1.000 | 3-9 | 179.444 | 0.060 | 196.545 | 0.086 |
| ops_airline | 1.000 | 4-10 | 179.431 | -0.486 | 182.222 | -0.466 |
| ops_airline | 1.000 | 5-11 | 164.175 | 0.159 | 237.263 | 0.107 |
| ops_airline | 1.000 | 6-12 | 186.718 | -0.288 | 241.963 | -0.165 |
| ops_airline | 0.500 | 1-7 | 218.149 | -0.353 | 293.597 | -0.156 |
| ops_airline | 0.500 | 2-8 | 211.321 | -0.525 | 224.035 | -0.509 |
| ops_airline | 0.500 | 3-9 | 179.389 | 0.046 | 196.508 | 0.057 |
| ops_airline | 0.500 | 4-10 | 178.806 | -0.175 | 181.611 | -0.167 |
| ops_airline | 0.500 | 5-11 | 163.963 | 0.097 | 237.128 | 0.062 |
| ops_airline | 0.500 | 6-12 | 186.268 | -0.075 | 241.631 | -0.041 |
| queue | 1.000 | 1-7 | 218.112 | -0.095 | 293.407 | 0.077 |
| queue | 1.000 | 2-8 | 211.560 | 0.035 | 224.139 | 0.150 |
| queue | 1.000 | 3-9 | 179.136 | 0.402 | 196.105 | 0.533 |
| queue | 1.000 | 4-10 | 178.664 | 0.371 | 181.401 | 0.437 |
| queue | 1.000 | 5-11 | 163.906 | 0.486 | 236.836 | 0.466 |
| queue | 1.000 | 6-12 | 186.761 | -0.333 | 241.805 | -0.035 |
| queue | 0.500 | 1-7 | 217.635 | 0.119 | 293.173 | 0.133 |
| queue | 0.500 | 2-8 | 210.489 | 0.265 | 223.129 | 0.302 |
| queue | 0.500 | 3-9 | 179.169 | 0.292 | 196.222 | 0.348 |
| queue | 0.500 | 4-10 | 178.338 | 0.349 | 181.112 | 0.382 |
| queue | 0.500 | 5-11 | 163.710 | 0.406 | 236.829 | 0.314 |
| queue | 0.500 | 6-12 | 186.131 | 0.072 | 241.425 | 0.129 |
| queue_position | 1.000 | 1-7 | 218.457 | -0.411 | 293.607 | -0.060 |
| queue_position | 1.000 | 2-8 | 210.926 | 0.633 | 223.457 | 0.756 |
| queue_position | 1.000 | 3-9 | 179.261 | 0.263 | 196.151 | 0.486 |
| queue_position | 1.000 | 4-10 | 178.693 | 0.338 | 181.429 | 0.406 |
| queue_position | 1.000 | 5-11 | 164.032 | 0.333 | 237.000 | 0.328 |
| queue_position | 1.000 | 6-12 | 186.238 | 0.227 | 241.515 | 0.205 |
| queue_position | 0.500 | 1-7 | 217.814 | -0.045 | 293.276 | 0.063 |
| queue_position | 0.500 | 2-8 | 210.290 | 0.453 | 222.901 | 0.506 |
| queue_position | 0.500 | 3-9 | 179.251 | 0.200 | 196.265 | 0.304 |
| queue_position | 0.500 | 4-10 | 178.421 | 0.256 | 181.195 | 0.291 |
| queue_position | 0.500 | 5-11 | 163.805 | 0.290 | 236.934 | 0.226 |
| queue_position | 0.500 | 6-12 | 185.994 | 0.219 | 241.377 | 0.169 |
| rotation | 1.000 | 1-7 | 218.140 | -0.120 | 293.605 | -0.058 |
| rotation | 1.000 | 2-8 | 211.567 | 0.028 | 224.296 | 0.009 |
| rotation | 1.000 | 3-9 | 179.501 | -0.004 | 196.569 | 0.061 |
| rotation | 1.000 | 4-10 | 179.096 | -0.112 | 181.883 | -0.094 |
| rotation | 1.000 | 5-11 | 164.282 | 0.030 | 237.245 | 0.122 |
| rotation | 1.000 | 6-12 | 186.484 | -0.036 | 241.768 | -0.004 |
| rotation | 0.500 | 1-7 | 217.801 | -0.034 | 293.387 | -0.013 |
| rotation | 0.500 | 2-8 | 210.741 | 0.025 | 223.450 | 0.015 |
| rotation | 0.500 | 3-9 | 179.424 | 0.008 | 196.525 | 0.040 |
| rotation | 0.500 | 4-10 | 178.692 | -0.047 | 181.493 | -0.037 |
| rotation | 0.500 | 5-11 | 164.022 | 0.026 | 237.122 | 0.067 |
| rotation | 0.500 | 6-12 | 186.193 | 0.005 | 241.566 | 0.013 |
| runway_sequence | 1.000 | 1-7 | 218.405 | -0.364 | 293.637 | -0.080 |
| runway_sequence | 1.000 | 2-8 | 211.814 | -0.205 | 224.496 | -0.169 |
| runway_sequence | 1.000 | 3-9 | 179.460 | 0.042 | 196.315 | 0.320 |
| runway_sequence | 1.000 | 4-10 | 179.220 | -0.250 | 181.961 | -0.179 |
| runway_sequence | 1.000 | 5-11 | 164.191 | 0.140 | 237.101 | 0.243 |
| runway_sequence | 1.000 | 6-12 | 186.353 | 0.105 | 241.547 | 0.179 |
| runway_sequence | 0.500 | 1-7 | 217.888 | -0.113 | 293.367 | 0.001 |
| runway_sequence | 0.500 | 2-8 | 210.841 | -0.069 | 223.523 | -0.050 |
| runway_sequence | 0.500 | 3-9 | 179.366 | 0.072 | 196.363 | 0.205 |
| runway_sequence | 0.500 | 4-10 | 178.705 | -0.061 | 181.481 | -0.024 |
| runway_sequence | 0.500 | 5-11 | 163.940 | 0.125 | 237.024 | 0.150 |
| runway_sequence | 0.500 | 6-12 | 186.105 | 0.100 | 241.436 | 0.120 |
| service_history | 1.000 | 1-7 | 218.282 | -0.251 | 293.679 | -0.109 |
| service_history | 1.000 | 2-8 | 210.889 | 0.668 | 223.554 | 0.670 |
| service_history | 1.000 | 3-9 | 179.462 | 0.039 | 196.557 | 0.074 |
| service_history | 1.000 | 4-10 | 178.933 | 0.071 | 181.700 | 0.108 |
| service_history | 1.000 | 5-11 | 164.185 | 0.148 | 237.146 | 0.205 |
| service_history | 1.000 | 6-12 | 186.955 | -0.542 | 242.155 | -0.325 |
| service_history | 0.500 | 1-7 | 217.854 | -0.082 | 293.409 | -0.028 |
| service_history | 0.500 | 2-8 | 210.406 | 0.343 | 223.081 | 0.345 |
| service_history | 0.500 | 3-9 | 179.372 | 0.066 | 196.488 | 0.078 |
| service_history | 0.500 | 4-10 | 178.584 | 0.073 | 181.374 | 0.094 |
| service_history | 0.500 | 5-11 | 163.933 | 0.134 | 237.044 | 0.133 |
| service_history | 0.500 | 6-12 | 186.359 | -0.173 | 241.703 | -0.101 |
| trace_queue | 1.000 | 1-7 | 217.980 | 0.026 | 293.466 | 0.036 |
| trace_queue | 1.000 | 2-8 | 211.284 | 0.295 | 223.872 | 0.387 |
| trace_queue | 1.000 | 3-9 | 178.905 | 0.659 | 196.134 | 0.503 |
| trace_queue | 1.000 | 4-10 | 178.603 | 0.439 | 181.410 | 0.427 |
| trace_queue | 1.000 | 5-11 | 163.761 | 0.663 | 236.984 | 0.342 |
| trace_queue | 1.000 | 6-12 | 186.281 | 0.181 | 241.586 | 0.146 |
| trace_queue | 0.500 | 1-7 | 217.613 | 0.139 | 293.239 | 0.088 |
| trace_queue | 0.500 | 2-8 | 210.369 | 0.378 | 223.019 | 0.401 |
| trace_queue | 0.500 | 3-9 | 179.068 | 0.404 | 196.255 | 0.314 |
| trace_queue | 0.500 | 4-10 | 178.354 | 0.331 | 181.167 | 0.322 |
| trace_queue | 0.500 | 5-11 | 163.671 | 0.453 | 236.930 | 0.229 |
| trace_queue | 0.500 | 6-12 | 185.949 | 0.267 | 241.366 | 0.178 |
| trace_state | 1.000 | 1-7 | 217.868 | 0.130 | 293.484 | 0.024 |
| trace_state | 1.000 | 2-8 | 211.373 | 0.212 | 224.102 | 0.182 |
| trace_state | 1.000 | 3-9 | 179.393 | 0.116 | 196.490 | 0.142 |
| trace_state | 1.000 | 4-10 | 179.080 | -0.094 | 181.868 | -0.077 |
| trace_state | 1.000 | 5-11 | 164.330 | -0.029 | 237.437 | -0.040 |
| trace_state | 1.000 | 6-12 | 186.484 | -0.036 | 242.031 | -0.222 |
| trace_state | 0.500 | 1-7 | 217.665 | 0.092 | 293.328 | 0.028 |
| trace_state | 0.500 | 2-8 | 210.647 | 0.115 | 223.356 | 0.100 |
| trace_state | 0.500 | 3-9 | 179.363 | 0.075 | 196.480 | 0.086 |
| trace_state | 0.500 | 4-10 | 178.680 | -0.034 | 181.481 | -0.025 |
| trace_state | 0.500 | 5-11 | 164.042 | 0.000 | 237.216 | -0.013 |
| trace_state | 0.500 | 6-12 | 186.175 | 0.025 | 241.682 | -0.084 |

Airport × fold results for both populations and shrink values are included in **scores.csv** (group=airport_fold). Qualification uses these joint results, not just the pooled airport scores.

## Feature importance and null results

- **airline_queue** most-used features by summed training gain: qop_t_heavy_share, qop_b_heavy_share, qop_t_mean_F, qop_b_mean_F, qop_winter_b_n, qop_mid_n, qop_b_n, qop_t_mean_age.
  **Null by the requested criterion:** airline_queue qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **arrival_ground** most-used features by summed training gain: in_apt_t_mean_taxi, in_apt_b_minus_outgoing, in_apt_t_minus_outgoing, in_stand_b_mean_remaining, in_apt_b_mean_taxi, in_apt_t_mean_age, in_apt_t_heavy_share, in_apt_b_mean_age.
  **Null by the requested criterion:** arrival_ground qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **banks** most-used features by summed training gain: bank_oprw_60m_late_mean, bank_airport_60m_late_mean, bank_oprw_30m_late_mean, bank_op_60m_heavy_share, bank_op_share_60m, bank_airport_60m_heavy_share, bank_airport_60m_count, bank_winter_op15.
  **Null by the requested criterion:** banks qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **banks_structure** most-used features by summed training gain: bank_op_60m_heavy_share, bank_oprw_60m_heavy_share, bank_airport_60m_heavy_share, bank_op_share_60m, bank_winter_op15, bank_airport_60m_count, bank_oprw_prev_gap, bank_op_30m_heavy_share.
  **Null by the requested criterion:** banks_structure qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **nmstate** most-used features by summed training gain: nm_aobt_apt_3h_n, nm_aobt_apt_3h_late_share, nm_eobt_apt_own_minus_recent, nm_aobt_apt_1h_n, nm_aobt_op_3h_n, nm_eobt_rw_3h_sd, nm_iobt_apt_own_minus_recent, nm_aobt_rw_1h_n.
  **Null by the requested criterion:** nmstate qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **ops** most-used features by summed training gain: ops_airport_dep_t_1h_mean, ops_airport_dep_t_3h_n, ops_airport_dep_t_1h_n, ops_op_dep_t_3h_mean, ops_op_dep_t_1h_mean, ops_airport_dep_b_3h_n, ops_airport_arr_t_3h_sd, ops_airport_dep_b_3h_sd.
  **Null by the requested criterion:** ops qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **ops_airline** most-used features by summed training gain: ops_op_dep_t_1h_mean, ops_op_dep_t_1h_n, ops_op_dep_t_3h_mean, ops_op_arr_t_3h_mean, ops_op_dep_b_3h_mean, ops_op_dep_t_3h_n, ops_op_arr_b_3h_mean, ops_op_arr_b_3h_n.
  **Null by the requested criterion:** ops_airline qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **queue** most-used features by summed training gain: qrw_b_mean_F, qrw_t_mean_F, qrw_arrived_during, qapt_arrived_during, qapt_b_n, qapt_winter_b_n, qapt_b_heavy_share, qrw_t_mean_age.
  **Null by the requested criterion:** queue qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **queue_position** most-used features by summed training gain: qapt_arrived_during, qrw_arrived_during, qapt_t_n, qapt_b_n, qrw_t_n, qapt_cleared_ahead, qrw_b_n, qapt_net_growth.
  **Null by the requested criterion:** queue_position qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **rotation** most-used features by summed training gain: tail_previous_takeoff_delay_recovered, tail_previous_takeoff_age, tail_previous_takeoff_delay, tail_previous_local_takeoff_age, tail_previous_local_takeoff_delay, tail_known, tail_arr_inblock_trace_error, tail_observed_departures_today.
  **Null by the requested criterion:** rotation qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **runway_sequence** most-used features by summed training gain: seqrw_prev_departure_streak, seqapt_heavies_during_pred_taxi, seqrw_gap_after_heavy_mean10, seqapt_arrivals_during_pred_taxi, seqapt_gap_after_arrival_mean10, seqrw_previous_heavy_gap, seqapt_gap_after_heavy_mean10, seqrw_heavies_during_pred_taxi.
  **Null by the requested criterion:** runway_sequence qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **service_history** most-used features by summed training gain: flight_history_nm_gap_672h_sd, flight_history_nm_gap_24h_mean, flight_history_nm_gap_672h_mean, flight_history_nm_gap_168h_mean, flight_history_delay_672h_late_share, flight_history_nm_gap_72h_mean, flight_history_nm_gap_168h_sd, flight_history_nm_gap_672h_n.
  **Null by the requested criterion:** service_history qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **trace_queue** most-used features by summed training gain: trace_qrw_b_mean_age, trace_qapt_b_n, trace_qrw_t_mean_age, trace_qapt_b_heavy_share, trace_qapt_t_mean_age, trace_qrw_b_n, trace_qapt_b_mean_age, trace_qrw_b_heavy_share.
  **Null by the requested criterion:** trace_queue qualifies at neither shrink. Small gains are not presented as qualifying discoveries.
- **trace_state** most-used features by summed training gain: trace_proxy_error_rw_t_3h_sd, trace_proxy_error_apt_t_3h_sd, trace_proxy_error_apt_b_3h_sd, trace_proxy_error_apt_b_3h_mean, trace_proxy_error_rw_b_3h_mean, trace_proxy_error_rw_b_3h_sd, trace_proxy_error_rw_t_3h_mean, trace_proxy_error_apt_b_1h_n.
  **Null by the requested criterion:** trace_state qualifies at neither shrink. Small gains are not presented as qualifying discoveries.

## Artifacts

- build_features.py: reproducible feature construction; evaluate.py: evaluation and incremental report writer.
- departure_index.parquet: full train/rank ID order, airport, F and month; candidate_*.parquet: all tested families, including nulls.
- feature_table_*.parquet: qualifying families only, with MVT_ID + candidate features for **all 2025 and 2026 departures**. They are local hard links to the candidate files, so no duplicate data storage.
- scores.csv: ordinary/all scores overall, airport, fold and airport×fold at both shrink values; qualification.csv: threshold decisions.
- oof_correction_*.npy: corrections in exact supplied prc_F_val12.parquet ID order; partial_*: restart checkpoints.
- importance_*.csv, profile_*.csv, data_profile.json and model_parameters.json: training importance, missingness, source audit and fixed settings.

## Limitations and validation status

- Research is exploratory across several families and two shrinks; these folds are not an untouched final confirmation set. A qualification is the user’s screening rule, not statistical significance or a leaderboard result.
- Supplied F is held fixed. Queue features use each movement’s provided OOF prediction rather than freshly nested F fits; the user-requested setup does not establish strict independence of neighbor F predictions from an outer held-out month pair.
- ADS-B identity covers about 61%; previous landing/in-block about 19.5%. Rotation counts refer to observed departures in the ten-airport dataset, not every leg flown. Handler identity is unavailable; stand-prefix state is an explicitly labeled proxy.
- Genuine production lift requires integrating the saved features into the intended stack and checking interactions. A residual-family result need not translate one-for-one into a base-model gain.
- No 2026 scoring or residual correction submission is performed. Additional independent feature-value and score arithmetic checks are recorded in validation.json when completed.

## Independent validation

Validation status: **passed**, 3285 checks. Deterministic brute-force comparisons use 40 rows spanning both years and all ten airports; metric arithmetic uses completed overall scores. See validate_results.py and validation.json.

Tail-arrival matching consistency (not ground-truth identity precision): {"tail_known_share": 0.6071954965591431, "arrival_match_share": 0.1768132895231247, "matched_same_operator_share": 0.9500272274017334, "matched_same_stand_share": 0.8754149079322815, "previous_takeoff_share": 0.3834176719256196}.

High-confidence ADS-B taxi-proxy coverage: 16.458% of all departures. Groups with no usable observations remain missing; LightGBM handles these missing states.

## Important audit finding in prior context exports

Across **2,429,888** supplied prior runway-context rows, ±5/10/15/30-minute counts **all equal full airport-day-runway group size minus one (100%)**. For 2,415,304 nonzero gaps, exported gap / true UTC gap has median **0.001000000**. The prior builder divides microsecond integer timestamps by 1e9, compressing time by 1000; within-day windows consequently span the entire day.

The ±30/60/120-minute stand-area arrival counts are identical on **100.0%** of rows as well. Twenty airport/year examples in existing_context_audit_samples.csv show true ±5-minute runway counts of 1–6, rather than the legacy full-day totals.

This establishes an issue in the **supplied exports**, and does not prove that every internal F feature has the same implementation. F remains fixed. Corrected duplicates were not tested as new families, per the user’s instruction. Rescaling numeric gaps alone preserves split ordering in retrained tree models; repairing the window aggregation changes feature information and needs a separate integration test. No RMSE gain from this repair is claimed. See audit_existing_context.py and existing_context_audit.json.

No qualifying feature_table parquet was created. All 14 tested candidate tables, including the three ablations, remain saved with MVT_ID and features for both years.

## Completion

Completed 2026-10-06T15:15:12.419184+00:00 in 46.77 minutes, within the 100-minute budget. 11 families + 3 ablations, 90 six-fold model fits including control. All 2,429,888 departure IDs are retained in every candidate table. Measured validation peak process RSS: 6.739 GB. See RUN_COMPLETE.json and input_manifest.json.

## Reproduce locally

Run with `<project_root>/.venv/bin/python` from this directory:

```sh
python build_features.py --families queue rotation ops banks nmstate trace_state trace_queue airline_queue service_history runway_sequence arrival_ground
python make_variants.py
python evaluate.py --families control queue rotation ops banks nmstate trace_state trace_queue airline_queue service_history runway_sequence arrival_ground banks_structure ops_airline queue_position --threads 4
python validate_results.py
python audit_existing_context.py
python evaluate.py --report-only
```

Evaluation resumes completed fold/OOF files. To rerun changed inputs/features/models, remove the corresponding partial_* and oof_correction_* files **in this output directory** before evaluation. Do not silently reuse checkpoints after changing features or settings. All scripts read fixed local paths listed in build_features.py.

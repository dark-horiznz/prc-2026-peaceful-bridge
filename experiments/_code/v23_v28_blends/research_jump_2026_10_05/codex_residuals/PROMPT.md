Research task (analysis only; do NOT submit anything anywhere, do NOT touch Kaggle or any leaderboard or network service, do NOT modify files outside the current working directory, which is your output folder).

## Context
EUROCONTROL PRC Data Challenge 2026: predict departure taxi-out time TAXITIME_SEC = takeoff (MVT_TIME_UTC) - off-block (BLOCK_TIME_UTC) in seconds for Jan+Jul 2026 departures at 10 airports (EDDF EDDM EGLL EHAM LEBL LEMD LFPG LIRF LSZH LTFM). Metric RMSE (uncapped labels). Our team's public score is 241.87; the leader is 213.9. Validation protocol: Jan+Jul 2025 held out (model trained on the other 10 months of 2025).

## Data (all local, read-only)
- `<scratch>`: all movements (4.86M rows; 2025 training + 2026 ranking). Columns: MVT_ID, FLIGHT_ID, FLIGHT, FLIGHT_RULE, ADEP, ADES, PHASE ('DEP'/'ARR'), MVT_TIME_UTC (takeoff for DEP, landing for ARR), BLOCK_TIME_UTC (off-block for DEP, in-block for ARR; NaT for 2026 departures = what we predict), SCHED_TIME_UTC, AIRCRAFT_TYPE, RUNWAY, STAND, TAXITIME_SEC (label; NaN for 2026 DEP), NM flight fields with suffix _f: LOBT_f, CALLSIGN_f, IOBT_f, EOBT_1_f, ARVT_1_f, AOBT_3_f (NM actual off-block, minute resolution), ARVT_3_f, MARKET_SEGMENT_f, FLIGHT_TYPE_f, AIRCRAFT_OPERATOR_f, WK_TBL_CAT_f, etc. Column `split` = 'train' (2025) or 'rank' (2026). Times are naive UTC datetimes.
- `<scratch>`: our CURRENT BEST system's out-of-fold predictions for Jan+Jul 2025 departures (344,419 rows). Columns: MVT_ID, day, apt, y (label), P (final prediction), A/B/C (three component systems), ev ('adsb'/'opdi'/'none' = which ground-track evidence existed for that flight). Validation RMSE of P = 295.15 (dominated by a few huge labels; on labels <= 7200 s it is ~218).
- `<scratch>`: per-departure ADS-B ground evidence (adsb.lol, both years), keyed by MVT_ID (seconds relative to the departure's own takeoff record; e.g. taxi_left_st = takeoff minus time the aircraft left its stand; NaN when no track).
- Python with pandas/numpy/lightgbm/sklearn: `<project_root>/.venv/bin/python`. Machine: 10-core M4, 24 GB RAM (keep memory under ~10 GB; read only needed columns; another heavy job may be running, use num_threads<=6).

## Known facts (do not re-derive)
- Off-block at EDDM EGLL LEBL LEMD LFPG LIRF LTFM is minute-resolution + uniform +-6 s jitter; EDDF EHAM LSZH are second-resolution.
- At LTFM the NM AOBT_3 is just takeoff minus a default taxi time (19/20/24/25 min plateaus), i.e. no information.
- Rome (LIRF) has 'copy' rows where BLOCK = SCHED +-6 s (~17% of rows); studied separately, deprioritise Rome copy classification.
- If a departure has an NM record (LOBT_f present) then |BLOCK - LOBT| <= 3606 s always held in 2025.
- Our model already uses: time gaps T-SCHED, T-LOBT, T-IOBT, T-EOBT, T-AOBT_3, T-ARVT; counts of departures/arrivals in windows around takeoff, per runway; runway gaps; stand-level previous/next arrival in-block gaps; rotation (same operator inbound at same stand); taxi-in means of arrivals in windows; METAR weather; ADS-B and OPDI ground features; categorical stand/runway/operator/route/type/flight.
- An oracle that knew every other flight's residual in the same hour removes only 0-11% of MSE; daily airport-level context features (ADS-B offsets, taxi-in anomalies) gave no gain. Remaining error is mostly per-flight.
- On rows without ground evidence, a base trained WITHOUT ADS-B features plus a Kumo graph-model blend is ~2-3 RMSE better than our ADS-B-trained bases.

## What I want
Find label-free information (available at test time: NOT using any departure's label as a feature; arrivals' in-block times and taxi-in ARE available for 2026 and may be used) that explains the residual r = y - P of the current best system on ordinary rows (y <= 7200), per airport. Priorities: LTFM, LFPG, EGLL, LEBL, LEMD, then others. Ideas (and your own): pushback order inference from takeoff order vs SCHED/LOBT order within runway and stand groups, departure-queue reconstruction per runway, aircraft-type x stand interactions, inbound-aircraft linkage via FLIGHT_ID/ARVT or callsign, taxiway/apron conflicts within the same stand group (several departures from neighbouring stands taking off close together), delay propagation, wrong/rare runway or stand codes, de-icing proxies, departures whose takeoff is out of SCHED order, etc.
Method: day-grouped K-fold (GroupKFold by `day`, K>=5) LightGBM on r (clipped to +-1800) with candidate features + P + airport; always report the control model with only P and airport. Report MSE reduction per airport vs no correction. Be careful about leakage. Report honestly; null results are fine.

## Output
Write scripts and a concise REPORT.md (findings table: feature set, airport, rows, MSE before/after, % reduction, notes; what did not work) into the current directory. If any feature set gives a >2% MSE reduction at some airport over the control, also save the feature table as parquet (MVT_ID + features, for both 2025 and 2026 departures). Keep runtime under ~90 minutes. Final message: top findings with numbers.

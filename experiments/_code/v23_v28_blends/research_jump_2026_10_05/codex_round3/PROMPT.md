Research task (local only; do NOT submit anything, do NOT touch Kaggle, leaderboards or network services; write only in the current working directory).

## Context
EUROCONTROL PRC Data Challenge 2026: predict departure taxi-out time = takeoff (MVT_TIME_UTC) - off-block (BLOCK_TIME_UTC), seconds, for Jan+Jul 2026 departures at 10 European airports; metric RMSE. Our best base system "F" = CatBoost on ~227 features + ADS-B/OPDI corrector + Rome copy model + context stage-3. A previous research round found that label-free CONTEXT features (runway takeoff-order vs schedule/NM-time order, nearest same-stand arrivals, stand-area arrival pressure) gave -2 RMSE on the base. We want MORE such feature families.

## Data (read-only)
- `<scratch>`: all movements (2025 'train' + Jan/Jul 2026 'rank'); columns MVT_ID, FLIGHT, FLIGHT_ID, ADEP, ADES, PHASE ('DEP'/'ARR'), MVT_TIME_UTC (takeoff/landing), BLOCK_TIME_UTC (off/in-block; NaT for 2026 departures), SCHED_TIME_UTC, AIRCRAFT_TYPE, RUNWAY, STAND, TAXITIME_SEC (label; NaN for 2026 DEP), NM: LOBT_f, IOBT_f, EOBT_1_f, AOBT_3_f (minute res.), ARVT_1_f, ARVT_3_f, CALLSIGN_f, AIRCRAFT_OPERATOR_f, AIRCRAFT_TYPE_f, WK_TBL_CAT_f, MARKET_SEGMENT_f, FLIGHT_TYPE_f, ADES_FILED_f; split.
- `<scratch>`: F's out-of-fold predictions for ALL 2025 departures (MVT_ID, y, mo, fold = month pair '1-7'..'6-12', apt, final). `<scratch>`: F for 2026 rows (MVT_ID, pred).
- ADS-B per departure (adsb.lol): `<scratch>` (MVT_ID, hex, reg = aircraft registration, taxi_left_st, prev_landing, prev_inblock, ...).
- Existing context features (already in F, do not just re-add): `<project_root>/research_jump_2026_10_05/codex_residuals/feature_table_runway_order_queue.parquet`, `feature_table_arrival_turn.parquet`; F's base also has: T-SCHED/LOBT/IOBT/EOBT/AOBT_3/ARVT gaps, departures/arrivals counts in windows (airport, runway), runway gaps, stand previous/next arrival gaps, rotation (same operator inbound at same stand), taxi-in means, METAR weather, ADS-B and OPDI features, LOBT window flags, categorical stand/runway/operator/route/type/flight.
- Python: `<project_root>/.venv/bin/python` (pandas, numpy, lightgbm, sklearn, torch). Machine M4 10 cores 24 GB; use <= 6 threads, RAM < 10 GB.

## Ideas to test (plus your own; each must be LABEL-FREE: no departure labels as inputs; arrivals' in-block/taxi-in are allowed)
1. Second-pass queue reconstruction: use F's predicted off-block time for every departure (T - F_pred; for 2025 use the OOF value) to count aircraft taxiing (pushed back, not yet airborne) at this flight's predicted off-block and at its takeoff, per airport and per runway; and its predicted position in that queue. Especially for LTFM/LFPG where NM AOBT is useless or noisy.
2. Aircraft-rotation via ADS-B registration (reg/hex): the same tail's previous arrival at this airport (landing/in-block delay vs its schedule, its taxi-in), previous departure that day (its takeoff delay), number of legs flown that day.
3. Airline-day / handler-day operational state: mean departure delay (T - SCHED) and mean arrival in-block delay of the same airline at this airport over the previous 1-3 h (label-free).
4. Bank/wave structure: departures scheduled within +-15 min of this flight's SCHED by the same airline (hub banks), share of heavy aircraft in the queue, de-icing season interactions.
5. Anything else you find.
## Protocol
Stage-3 style residual model on r = clip(y - F, +-1800) with candidate features + F + airport, cross-month (6 month-pair folds: train on other 10 months, score held-out pair). Always report the control (F + airport only). Report per airport and per fold, ordinary rows (y <= 7200) and all rows, at shrink 1.0 and 0.5. A feature family counts if it beats control by >= 1% ordinary MSE overall and >= 4/6 folds, or >= 3% at a single airport with >= 4/6 folds there. Save qualifying feature tables (MVT_ID + features for 2025 AND 2026 departures) as parquet. Report null results honestly.
## Output
REPORT.md + scripts + feature parquets in the current directory. HARD time budget: finish and write REPORT.md within 100 minutes (write partial results early and update). Final message: top findings with numbers.

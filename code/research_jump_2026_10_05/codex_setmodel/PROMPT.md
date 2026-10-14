Research + build task (local only; do NOT submit anything, do NOT touch Kaggle, any leaderboard or network service except pip installs from PyPI if strictly needed; write only inside the current working directory).

## Goal
Find a NEW model family that improves our best system for the EUROCONTROL PRC 2026 taxi-out challenge (predict departure taxi-out = takeoff MVT_TIME_UTC - off-block BLOCK_TIME_UTC, seconds; metric RMSE; Jan+Jul 2026 test). Our current best system "E" is a CatBoost base + ADS-B/OPDI corrector + Rome copy model + context features. Tree models on hand-made features have plateaued. The hypothesis: the airport's joint state (all departures and arrivals around a flight's takeoff: runway queue, stand-area traffic, takeoff ORDER vs schedule/NM-time order, arrivals' taxi-in) contains interaction information that GBDTs see only through hand-made aggregates. Hand-made runway-order and same-stand-arrival features already gave -2 RMSE on the base, so learned set/sequence interactions may give more, especially at LTFM (Istanbul) and LFPG (Paris), where no ADS-B ground data exists.

Build and evaluate a learned set/attention model (e.g. a set transformer / attention over neighbour flights, or a GNN over flights linked by time/runway/stand) used as a STACKER on top of E: predict r = clip(y - E_pred, -1800, 1800) from (a) the flight's own features and E_pred and (b) a set of neighbouring movements at the same airport within e.g. +-60 min of its takeoff (departures: their takeoff times relative to ours, runway/stand ids or embeddings, schedule/LOBT/IOBT/EOBT/AOBT_3 times relative to their takeoff, E's prediction for them (allowed: E's predictions are label-free model outputs for every row); arrivals: landing and in-block times relative to our takeoff, taxi-in, stand/runway). NO labels of other departures may be used as inputs (for 2026 they do not exist); arrivals' in-block/taxi-in ARE available for 2026. Also try a simpler strong baseline stacker (LightGBM on E_pred + flight features + hand-made neighbour aggregates of E predictions, e.g. neighbours' E_pred mean/max in the same runway queue) - it must be beaten to claim value for the NN.

## Data (read-only)
- `<scratch>`: all movements (4.86M; columns MVT_ID, FLIGHT, ADEP, ADES, PHASE 'DEP'/'ARR', MVT_TIME_UTC, BLOCK_TIME_UTC (NaT for 2026 departures), SCHED_TIME_UTC, AIRCRAFT_TYPE, RUNWAY, STAND, TAXITIME_SEC (label; NaN for 2026 DEP), NM fields LOBT_f, IOBT_f, EOBT_1_f, AOBT_3_f (minute resolution), ARVT_1_f, ARVT_3_f, AIRCRAFT_OPERATOR_f, WK_TBL_CAT_f, split 'train' (2025) / 'rank' (2026)). Naive UTC datetimes.
- `<scratch>`: system E out-of-fold predictions for ALL 2025 departures (2,085,047 rows): MVT_ID, y (label), mo (month), fold (month pair '1-7','2-8',...,'6-12'), apt, final (= E_pred).
- `<scratch>`: E predictions for the 344,841 2026 ranking departures: MVT_ID, pred.
- Context features already used by E (do not just re-add them): `<project_root>/research_jump_2026_10_05/codex_residuals/feature_table_runway_order_queue.parquet` and `feature_table_arrival_turn.parquet`.
- Python env: `<project_root>/.venv/bin/python` (torch 2.14 with Apple MPS GPU available, lightgbm, pandas, numpy, sklearn). Machine: Apple M4, 10 CPU cores, 24 GB RAM; keep RAM < 12 GB; other jobs may run (use <= 6 CPU threads).

## Protocol (strict)
- Cross-month: for each of the 6 month-pair folds, train on the other 10 months' rows, predict the held-out pair. Report on (i) Jan+Jul (fold '1-7') and (ii) all months: MSE of E vs E + stacker, per airport, on ALL rows and on ordinary rows (y <= 7200). Also report a control stacker with only E_pred + airport (to separate calibration from real signal).
- Shrinkage: also report E + 0.5*stacker.
- Skip/zero the stacker where E has hard overrides is not needed; just clip the correction to +-1800.
- A result counts only if the stacker reduces ordinary-row MSE vs E by >= 1% overall cross-month AND improves at least 4 of 6 folds. Report null results honestly.
- If it qualifies: fit on all 2025 rows, predict the 2026 rows, and save `stacker_rank.parquet` (MVT_ID, corr) plus `stacker_oof.parquet` (MVT_ID, fold, corr) for 2025.

## Output
REPORT.md (method, results table per fold and per airport, what failed), scripts, and the parquet files if qualifying, in the current directory. Time budget ~3 hours. Final message: top findings with numbers.

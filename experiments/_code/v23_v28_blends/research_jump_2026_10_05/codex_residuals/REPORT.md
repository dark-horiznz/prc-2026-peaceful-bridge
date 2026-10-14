# Residual Feature Research Report

Scope: Jan+Jul 2025 departures with `y <= 7200`, evaluated by day-grouped GroupKFold residual LightGBM with K=5. Target residual was clipped to +/-1800 seconds. Features were label-free for departures; arrival in-block/taxi-in fields were used only in the arrival-turn block.

Baseline `before` is the supplied current-best prediction `P`. `control_p_apt` is the required residual model using only `P + airport`. `% reduction` is vs the uncorrected `P`; `vs control` is vs `control_p_apt`.

## Findings Table

| feature set | airport | rows | MSE before | MSE after | % reduction | vs control | notes |
|---|---:|---:|---:|---:|---:|---:|---|
| control_p_apt | LTFM | 46538 | 59637.7 | 59516.1 | 0.20% |  | calibration/control only |
| control_p_apt | LFPG | 39603 | 58166.9 | 58061.3 | 0.18% |  | calibration/control only |
| control_p_apt | EGLL | 40190 | 51056.2 | 51104.3 | -0.09% |  | calibration/control only |
| control_p_apt | LEBL | 28986 | 35477.0 | 35622.2 | -0.41% |  | calibration/control only |
| control_p_apt | LEMD | 35328 | 25848.2 | 25818.7 | 0.11% |  | calibration/control only |
| control_p_apt | EDDF | 36830 | 19180.0 | 19252.4 | -0.38% |  | calibration/control only |
| control_p_apt | EDDM | 27091 | 15634.2 | 15712.2 | -0.50% |  | calibration/control only |
| control_p_apt | EHAM | 40947 | 10295.9 | 10298.5 | -0.03% |  | calibration/control only |
| control_p_apt | LIRF | 26415 | 208786.2 | 207451.9 | 0.64% |  | calibration/control only |
| control_p_apt | LSZH | 22342 | 10712.6 | 10723.1 | -0.10% |  | calibration/control only |
| time_nm | LTFM | 46538 | 59637.7 | 57761.6 | 3.15% | 2.95% | takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag |
| time_nm | LFPG | 39603 | 58166.9 | 57433.0 | 1.26% | 1.08% | takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag |
| time_nm | EGLL | 40190 | 51056.2 | 51233.2 | -0.35% | -0.25% | takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag |
| time_nm | LEBL | 28986 | 35477.0 | 35509.0 | -0.09% | 0.32% | takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag |
| time_nm | LEMD | 35328 | 25848.2 | 25571.6 | 1.07% | 0.96% | takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag |
| time_nm | EDDF | 36830 | 19180.0 | 19043.5 | 0.71% | 1.09% | takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag |
| time_nm | EDDM | 27091 | 15634.2 | 15754.2 | -0.77% | -0.27% | takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag |
| time_nm | EHAM | 40947 | 10295.9 | 10394.2 | -0.95% | -0.93% | takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag |
| time_nm | LIRF | 26415 | 208786.2 | 195323.2 | 6.45% | 5.85% | takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag |
| time_nm | LSZH | 22342 | 10712.6 | 10695.5 | 0.16% | 0.26% | takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag |
| runway_order_queue | LTFM | 46538 | 59637.7 | 57431.8 | 3.70% | 3.50% | takeoff gaps/counts and order inversions within airport-day-runway |
| runway_order_queue | LFPG | 39603 | 58166.9 | 57400.8 | 1.32% | 1.14% | takeoff gaps/counts and order inversions within airport-day-runway |
| runway_order_queue | EGLL | 40190 | 51056.2 | 51445.8 | -0.76% | -0.67% | takeoff gaps/counts and order inversions within airport-day-runway |
| runway_order_queue | LEBL | 28986 | 35477.0 | 35556.9 | -0.23% | 0.18% | takeoff gaps/counts and order inversions within airport-day-runway |
| runway_order_queue | LEMD | 35328 | 25848.2 | 25588.5 | 1.00% | 0.89% | takeoff gaps/counts and order inversions within airport-day-runway |
| runway_order_queue | EDDF | 36830 | 19180.0 | 19172.0 | 0.04% | 0.42% | takeoff gaps/counts and order inversions within airport-day-runway |
| runway_order_queue | EDDM | 27091 | 15634.2 | 15599.3 | 0.22% | 0.72% | takeoff gaps/counts and order inversions within airport-day-runway |
| runway_order_queue | EHAM | 40947 | 10295.9 | 10373.6 | -0.75% | -0.73% | takeoff gaps/counts and order inversions within airport-day-runway |
| runway_order_queue | LIRF | 26415 | 208786.2 | 197704.1 | 5.31% | 4.70% | takeoff gaps/counts and order inversions within airport-day-runway |
| runway_order_queue | LSZH | 22342 | 10712.6 | 10786.8 | -0.69% | -0.59% | takeoff gaps/counts and order inversions within airport-day-runway |
| stand_apron_pressure | LTFM | 46538 | 59637.7 | 59073.3 | 0.95% | 0.74% | same-stand gaps/counts and stand-area departure pressure |
| stand_apron_pressure | LFPG | 39603 | 58166.9 | 57741.1 | 0.73% | 0.55% | same-stand gaps/counts and stand-area departure pressure |
| stand_apron_pressure | EGLL | 40190 | 51056.2 | 50927.9 | 0.25% | 0.35% | same-stand gaps/counts and stand-area departure pressure |
| stand_apron_pressure | LEBL | 28986 | 35477.0 | 35684.9 | -0.59% | -0.18% | same-stand gaps/counts and stand-area departure pressure |
| stand_apron_pressure | LEMD | 35328 | 25848.2 | 25736.8 | 0.43% | 0.32% | same-stand gaps/counts and stand-area departure pressure |
| stand_apron_pressure | EDDF | 36830 | 19180.0 | 19146.3 | 0.18% | 0.55% | same-stand gaps/counts and stand-area departure pressure |
| stand_apron_pressure | EDDM | 27091 | 15634.2 | 15767.2 | -0.85% | -0.35% | same-stand gaps/counts and stand-area departure pressure |
| stand_apron_pressure | EHAM | 40947 | 10295.9 | 10305.8 | -0.10% | -0.07% | same-stand gaps/counts and stand-area departure pressure |
| stand_apron_pressure | LIRF | 26415 | 208786.2 | 209202.3 | -0.20% | -0.84% | same-stand gaps/counts and stand-area departure pressure |
| stand_apron_pressure | LSZH | 22342 | 10712.6 | 10784.2 | -0.67% | -0.57% | same-stand gaps/counts and stand-area departure pressure |
| arrival_turn | LTFM | 46538 | 59637.7 | 58302.3 | 2.24% | 2.04% | nearest same-stand arrivals and stand-area arrival pressure |
| arrival_turn | LFPG | 39603 | 58166.9 | 56985.9 | 2.03% | 1.85% | nearest same-stand arrivals and stand-area arrival pressure |
| arrival_turn | EGLL | 40190 | 51056.2 | 49097.8 | 3.84% | 3.93% | nearest same-stand arrivals and stand-area arrival pressure |
| arrival_turn | LEBL | 28986 | 35477.0 | 35670.1 | -0.54% | -0.13% | nearest same-stand arrivals and stand-area arrival pressure |
| arrival_turn | LEMD | 35328 | 25848.2 | 25710.2 | 0.53% | 0.42% | nearest same-stand arrivals and stand-area arrival pressure |
| arrival_turn | EDDF | 36830 | 19180.0 | 19004.6 | 0.91% | 1.29% | nearest same-stand arrivals and stand-area arrival pressure |
| arrival_turn | EDDM | 27091 | 15634.2 | 15698.4 | -0.41% | 0.09% | nearest same-stand arrivals and stand-area arrival pressure |
| arrival_turn | EHAM | 40947 | 10295.9 | 10435.0 | -1.35% | -1.33% | nearest same-stand arrivals and stand-area arrival pressure |
| arrival_turn | LIRF | 26415 | 208786.2 | 201532.3 | 3.47% | 2.85% | nearest same-stand arrivals and stand-area arrival pressure |
| arrival_turn | LSZH | 22342 | 10712.6 | 10794.9 | -0.77% | -0.67% | nearest same-stand arrivals and stand-area arrival pressure |
| categorical_interactions | LTFM | 46538 | 59637.7 | 60668.4 | -1.73% | -1.94% | stand/runway/type/operator/route interactions and frequencies |
| categorical_interactions | LFPG | 39603 | 58166.9 | 59851.3 | -2.90% | -3.08% | stand/runway/type/operator/route interactions and frequencies |
| categorical_interactions | EGLL | 40190 | 51056.2 | 52063.8 | -1.97% | -1.88% | stand/runway/type/operator/route interactions and frequencies |
| categorical_interactions | LEBL | 28986 | 35477.0 | 36041.0 | -1.59% | -1.18% | stand/runway/type/operator/route interactions and frequencies |
| categorical_interactions | LEMD | 35328 | 25848.2 | 26023.2 | -0.68% | -0.79% | stand/runway/type/operator/route interactions and frequencies |
| categorical_interactions | EDDF | 36830 | 19180.0 | 19282.4 | -0.53% | -0.16% | stand/runway/type/operator/route interactions and frequencies |
| categorical_interactions | EDDM | 27091 | 15634.2 | 15974.0 | -2.17% | -1.67% | stand/runway/type/operator/route interactions and frequencies |
| categorical_interactions | EHAM | 40947 | 10295.9 | 10332.9 | -0.36% | -0.33% | stand/runway/type/operator/route interactions and frequencies |
| categorical_interactions | LIRF | 26415 | 208786.2 | 205578.8 | 1.54% | 0.90% | stand/runway/type/operator/route interactions and frequencies |
| categorical_interactions | LSZH | 22342 | 10712.6 | 10660.7 | 0.48% | 0.58% | stand/runway/type/operator/route interactions and frequencies |
| adsb_raw | LTFM | 46538 | 59637.7 | 59366.4 | 0.46% | 0.25% | raw ADS-B ground evidence columns only |
| adsb_raw | LFPG | 39603 | 58166.9 | 57936.8 | 0.40% | 0.21% | raw ADS-B ground evidence columns only |
| adsb_raw | EGLL | 40190 | 51056.2 | 51125.5 | -0.14% | -0.04% | raw ADS-B ground evidence columns only |
| adsb_raw | LEBL | 28986 | 35477.0 | 35689.3 | -0.60% | -0.19% | raw ADS-B ground evidence columns only |
| adsb_raw | LEMD | 35328 | 25848.2 | 25821.8 | 0.10% | -0.01% | raw ADS-B ground evidence columns only |
| adsb_raw | EDDF | 36830 | 19180.0 | 19176.9 | 0.02% | 0.39% | raw ADS-B ground evidence columns only |
| adsb_raw | EDDM | 27091 | 15634.2 | 15630.1 | 0.03% | 0.52% | raw ADS-B ground evidence columns only |
| adsb_raw | EHAM | 40947 | 10295.9 | 10272.1 | 0.23% | 0.26% | raw ADS-B ground evidence columns only |
| adsb_raw | LIRF | 26415 | 208786.2 | 209841.2 | -0.51% | -1.15% | raw ADS-B ground evidence columns only |
| adsb_raw | LSZH | 22342 | 10712.6 | 10830.0 | -1.10% | -1.00% | raw ADS-B ground evidence columns only |
| all_no_adsb | LTFM | 46538 | 59637.7 | 59188.7 | 0.75% | 0.55% | all non-ADS-B candidate blocks |
| all_no_adsb | LFPG | 39603 | 58166.9 | 59416.5 | -2.15% | -2.33% | all non-ADS-B candidate blocks |
| all_no_adsb | EGLL | 40190 | 51056.2 | 51731.9 | -1.32% | -1.23% | all non-ADS-B candidate blocks |
| all_no_adsb | LEBL | 28986 | 35477.0 | 36143.7 | -1.88% | -1.46% | all non-ADS-B candidate blocks |
| all_no_adsb | LEMD | 35328 | 25848.2 | 25891.1 | -0.17% | -0.28% | all non-ADS-B candidate blocks |
| all_no_adsb | EDDF | 36830 | 19180.0 | 19246.7 | -0.35% | 0.03% | all non-ADS-B candidate blocks |
| all_no_adsb | EDDM | 27091 | 15634.2 | 15979.8 | -2.21% | -1.70% | all non-ADS-B candidate blocks |
| all_no_adsb | EHAM | 40947 | 10295.9 | 10360.8 | -0.63% | -0.60% | all non-ADS-B candidate blocks |
| all_no_adsb | LIRF | 26415 | 208786.2 | 202996.2 | 2.77% | 2.15% | all non-ADS-B candidate blocks |
| all_no_adsb | LSZH | 22342 | 10712.6 | 10642.2 | 0.66% | 0.75% | all non-ADS-B candidate blocks |
| all_candidate | LTFM | 46538 | 59637.7 | 59224.0 | 0.69% | 0.49% | all candidate blocks including ADS-B |
| all_candidate | LFPG | 39603 | 58166.9 | 59420.1 | -2.15% | -2.34% | all candidate blocks including ADS-B |
| all_candidate | EGLL | 40190 | 51056.2 | 51811.6 | -1.48% | -1.38% | all candidate blocks including ADS-B |
| all_candidate | LEBL | 28986 | 35477.0 | 36154.3 | -1.91% | -1.49% | all candidate blocks including ADS-B |
| all_candidate | LEMD | 35328 | 25848.2 | 25887.9 | -0.15% | -0.27% | all candidate blocks including ADS-B |
| all_candidate | EDDF | 36830 | 19180.0 | 19256.7 | -0.40% | -0.02% | all candidate blocks including ADS-B |
| all_candidate | EDDM | 27091 | 15634.2 | 15939.5 | -1.95% | -1.45% | all candidate blocks including ADS-B |
| all_candidate | EHAM | 40947 | 10295.9 | 10364.2 | -0.66% | -0.64% | all candidate blocks including ADS-B |
| all_candidate | LIRF | 26415 | 208786.2 | 203373.5 | 2.59% | 1.97% | all candidate blocks including ADS-B |
| all_candidate | LSZH | 22342 | 10712.6 | 10646.3 | 0.62% | 0.72% | all candidate blocks including ADS-B |

## Top Positive Results vs Control

| feature set | airport | MSE after | vs control | % reduction vs P |
|---|---:|---:|---:|---:|
| time_nm | LIRF | 195323.2 | 5.85% | 6.45% |
| runway_order_queue | LIRF | 197704.1 | 4.70% | 5.31% |
| arrival_turn | EGLL | 49097.8 | 3.93% | 3.84% |
| runway_order_queue | LTFM | 57431.8 | 3.50% | 3.70% |
| time_nm | LTFM | 57761.6 | 2.95% | 3.15% |
| arrival_turn | LIRF | 201532.3 | 2.85% | 3.47% |
| all_no_adsb | LIRF | 202996.2 | 2.15% | 2.77% |
| arrival_turn | LTFM | 58302.3 | 2.04% | 2.24% |
| all_candidate | LIRF | 203373.5 | 1.97% | 2.59% |
| arrival_turn | LFPG | 56985.9 | 1.85% | 2.03% |
| arrival_turn | EDDF | 19004.6 | 1.29% | 0.91% |
| runway_order_queue | LFPG | 57400.8 | 1.14% | 1.32% |

## What Did Not Work

Several candidate/airport pairs were worse than the calibration control, so they should not be blindly added as global corrections:

| feature set | airport | vs control | note |
|---|---:|---:|---|
| categorical_interactions | LFPG | -3.08% | OOF residual correction increased MSE |
| all_candidate | LFPG | -2.34% | OOF residual correction increased MSE |
| all_no_adsb | LFPG | -2.33% | OOF residual correction increased MSE |
| categorical_interactions | LTFM | -1.94% | OOF residual correction increased MSE |
| categorical_interactions | EGLL | -1.88% | OOF residual correction increased MSE |
| all_no_adsb | EDDM | -1.70% | OOF residual correction increased MSE |
| categorical_interactions | EDDM | -1.67% | OOF residual correction increased MSE |
| all_candidate | LEBL | -1.49% | OOF residual correction increased MSE |
| all_no_adsb | LEBL | -1.46% | OOF residual correction increased MSE |
| all_candidate | EDDM | -1.45% | OOF residual correction increased MSE |
| all_candidate | EGLL | -1.38% | OOF residual correction increased MSE |
| arrival_turn | EHAM | -1.33% | OOF residual correction increased MSE |

## Artifacts

- `residual_feature_research.py`: full reproducible local script.
- `scores_by_airport.csv`: detailed score table.
- `validation_rows_used.parquet`: ordinary validation row IDs and supplied predictions.
- `feature_blocks.json`: columns in each feature block.
- Saved feature tables for feature sets with at least one airport >2% better than control: `feature_table_all_no_adsb.parquet`, `feature_table_arrival_turn.parquet`, `feature_table_runway_order_queue.parquet`, `feature_table_time_nm.parquet`.

## Caveats

- This is residual research on the supplied Jan+Jul 2025 OOF blend, not a leaderboard submission.
- Features use takeoff-time context and arrival in-block/taxi-in data as allowed by the prompt, but no departure label is used in feature construction.
- Some candidate blocks overlap information already used by the current best system; gains here indicate residual exploitable signal or calibration, not necessarily entirely novel production lift.

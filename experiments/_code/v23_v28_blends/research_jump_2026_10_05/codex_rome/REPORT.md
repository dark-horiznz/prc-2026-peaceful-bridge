**Rome schedule-copy research — 5 October 2026**

The new useful signal is the timing of the most recent arrival by the **same airline at the same stand**, especially when the outbound NM record is missing. Restricting this arrival context to NM-missing departures reduces exp13 mixture SSE by **2.66% overall** and **2.72% for delayed flights**, with improvement in **5/6 folds**. The unrestricted stand-and-airline context improves **2.12% overall**, **2.28% delayed**, and **6/6 folds**. Both pass the requested >2% total-SSE / ≥4-fold criterion.

These are modest improvements, not a sharp separation of every copy. They concern held-out 2025 labels; 2026 performance is unknown. All work used local read-only inputs, wrote inside this directory, and made no network, Kaggle, leaderboard, submission, or messaging calls.

The join selects the latest LIRF arrival with identical STAND and the first three characters of FLIGHT, within 48 hours before outbound takeoff. An arrival becomes available at max(landing, recorded in-block), which must be strictly before takeoff. This is a stand-and-airline operations proxy; it does not establish aircraft identity. The useful intervals are scheduled outbound off-block minus recorded inbound in-block, and takeoff minus the arrival observation time. Arrival delay, recorded taxi-in, NM arrival-time alignment, timestamp seconds and validity flags supply additional context. The winning set has 18 arrival features, set to missing when outbound AOBT_3_f is present; the gate uses an available input, not a departure label.

This join reaches **90.4% of NM-missing 2025 departures**, versus **1.1%** for the strict stand-and-aircraft-type join. Missing aircraft type was blocking the strict join in the high-error rows. Across all 2025 rows it reaches 98.5%. It requires no ADS-B coverage: January/July 2026 coverage is **98.4% / 98.4%**, with 107/276 NM-missing departures in those months.

For the winning SSE correction, feature importance concentrates on the arrival-to-schedule interval and arrival recency, followed by arrival block-versus-schedule discrepancy and arrival delay. The inbound copy flag itself has zero summed split gain in the SSE correction. Thus the evaluated extension concerns record timing and airline-constrained stand association beyond the previously tested simple inbound-copy indicator. Feature importance is descriptive and does not prove a causal handler mechanism.

**Comparison on identical rows.** SSE below is summed squared error in billions of seconds², computed from p*g+(1-p)*the original exp13 n. AUC is the arithmetic mean of six fold AUCs; pooled AUC is also saved in the CSV. Positive gain means lower SSE relative to exp13 p_sse.

| Model | All SSE (×10⁹) | All RMSE (s) | All AUC | Delayed SSE (×10⁹) | Delayed RMSE (s) | Delayed AUC | All / delayed SSE gain | Winning folds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exp13 p_log | 40.149986 | 499.86 | 0.867337 | 38.020296 | 622.61 | 0.873577 | -27.87% / -29.90% | 1/6 / 1/6 |
| exp13 p_sse | 31.399780 | 442.05 | 0.847027 | 29.268667 | 546.27 | 0.853384 | +0.00% / +0.00% | 0/6 / 0/6 |
| Arrival context, NM-missing gate | 30.566093 | 436.14 | 0.850986 | 28.473083 | 538.79 | 0.857144 | +2.66% / +2.72% | 5/6 / 5/6 |
| Arrival context, all departures | 30.734351 | 437.34 | 0.851632 | 28.601799 | 540.01 | 0.858509 | +2.12% / +2.28% | 6/6 / 6/6 |
| 50:50 gated model + exp13 | 30.746876 | 437.43 | 0.850324 | 28.637800 | 540.35 | 0.856609 | +2.08% / +2.16% | 6/6 / 6/6 |

The gated model reduces all-row RMSE from 442.05 to 436.14 seconds and delayed RMSE from 546.27 to 538.79 seconds. SSE-trained mixture weights have lower copy-label AUC than the log-loss classifier because their objective also compensates for errors in n. The matching binary model and its probabilities remain available in the saved evaluations and exports.

| Held-out months | Gated all SSE gain | Gated delayed gain | Unrestricted all gain | Unrestricted delayed gain | 50:50 gated all gain |
|---|---:|---:|---:|---:|---:|
| (1, 7) | +4.26% | +4.40% | +2.02% | +2.12% | +2.84% |
| (2, 8) | +2.51% | +2.63% | +2.63% | +2.75% | +2.14% |
| (3, 9) | +4.08% | +4.00% | +1.84% | +1.85% | +2.66% |
| (4, 10) | -0.71% | -0.78% | +1.80% | +2.32% | +0.17% |
| (5, 11) | +2.08% | +2.31% | +3.22% | +3.63% | +1.44% |
| (6, 12) | +2.34% | +2.27% | +1.55% | +1.56% | +2.35% |

**Where the gain comes from and how stable it is.** NM-missing rows are only 1,475/160,690 scored departures but account for 41.8% of baseline SSE. The gated model saves 0.7380 billion seconds² there, or **88.5% of its total SSE reduction**.

| Winning model subgroup | Rows | SSE reduction | Baseline AUC → new AUC |
|---|---:|---:|---:|
| NM missing | 1,475 | 5.62% | 0.9090 → 0.9243 |
| NM missing, delayed | 1,414 | 5.47% | 0.9097 → 0.9240 |
| NM present | 159,215 | 0.52% | 0.8448 → 0.8486 |

Two fresh seed pairs compare augmented models to freshly fitted matched baselines, using the same original n and the same folds. These are feature gains relative to each seed’s own baseline, not comparisons to a conveniently selected seed.

| Seed | All SSE reduction | Delayed SSE reduction | All winning folds |
|---|---:|---:|---:|
| 23 | 2.65% | 2.72% | 6/6 |
| 57 | 2.19% | 2.23% | 5/6 |

A 4,000-draw paired calendar-week bootstrap gives a wide descriptive 95% interval for the gated gain: **-0.56% to 5.64%**. The unrestricted context is **0.72% to 3.60%**; the fixed half blend is **0.40% to 3.62%**. The strongest estimate is sensitive to a few high-error weeks. These intervals do not correct for exploratory feature selection. The 50:50 blend was evaluated without fitting or selecting its weight; it passes the threshold at 2.08% and 6/6 folds and is supplied as a more conservative alternative.

**Other hypotheses and null results.** These direct augmented models use the same binary/SSE training recipe as exp13. Small AUC increases were not accepted as sufficient evidence.

| Hypothesis | All SSE gain | Delayed gain | All winning folds | All AUC |
|---|---:|---:|---:|---:|
| Calendar day rollover only | +1.13% | +1.22% | 4/6 | 0.848467 |
| Full local clock/calendar set | +0.96% | +1.01% | 6/6 | 0.848574 |
| NM identifier relative order/age | +0.90% | +1.00% | 4/6 | 0.847635 |
| Departure-profile handler peer groups | +0.74% | +0.89% | 3/6 | 0.849392 |
| Arrival-profile/stand handler peer groups | -0.91% | -0.90% | 2/6 | 0.849148 |
| Registration/hex history and sequence | -1.48% | -1.62% | 2/6 | 0.847473 |
| ADS-B-linked inbound interactions | -0.88% | -0.93% | 2/6 | 0.846468 |
| Strict stand/type arrival interactions | +0.38% | +0.38% | 4/6 | 0.850660 |
| Other-airline arrivals in stand neighbourhoods | -0.13% | -0.13% | 2/6 | 0.847922 |
| ADS-B stand position | +0.63% | +0.71% | 3/6 | 0.847451 |
| Stand geography consistency | -0.90% | -0.94% | 1/6 | 0.847346 |
| Outbound-linked destination arrival | -0.49% | -0.46% | 2/6 | 0.847394 |
| Callsign shape | -0.19% | -0.15% | 2/6 | 0.846933 |
| ADS-B takeoff timing/quality | -1.59% | -1.70% | 3/6 | 0.848119 |
| Scheduled-clock features only | -1.18% | -1.29% | 2/6 | 0.848371 |
| ADS-B availability control | +0.02% | +0.09% | 4/6 | 0.847851 |
| Broad initial combination | +0.71% | +0.77% | 4/6 | 0.850847 |
| Expanded combination | +1.20% | +1.32% | 5/6 | 0.851411 |
| Full fallback context + ADS-B | +1.82% | +2.04% | 5/6 | 0.850703 |
| Compact nine-field fallback | +0.83% | +0.94% | 4/6 | 0.849747 |
| Fallback + date rollover | +1.11% | +1.42% | 5/6 | 0.850166 |
| Fallback + stand geography | +0.96% | +1.02% | 5/6 | 0.850145 |
| Clock/fallback/callsign combination | +0.75% | +0.80% | 5/6 | 0.849720 |

Handler groups used 6 or 12 airline clusters learned from training-month copy profiles (separate ARR-based and historical DEP-based variants); peer-arrival windows of six hours and one day excluded the queried airline. Stand neighbourhood windows covered one/six/24 hours and also excluded its own airline. Registration target encodings excluded the outer holdout and excluded a training row’s own month. No prior 2026 departure labels were used. The destination-arrival experiment may use an event after takeoff and applies only to retrospective inference; it was unsuccessful and is absent from the qualifying feature sets.

ADS-B previous-landing matching restricted to airline and type within 15 minutes gives 86.5% stand agreement among matched rows, but reaches only about 9.1% of January 2026 departures and none in July. Its standalone copy-probability extension fails the SSE test. Learned stand geography from reliable ADS-B evidence covers only 5.3% of the full departure population and also fails. The calendar-date ablation reaches a modest 1.13% gain, below the requested threshold.

**Validation and remaining limitations.** Evaluation contains exactly 160,690 exp13 rows, including 98,082 with g>1,200 seconds. The 14 labels ≥85,000 seconds remain excluded from all fitting and scored comparisons. Every outer fold trains on the other ten months. Base flight/operator encodings and extra label histories omit the held-out pair; training encodings omit their own month. Normal-taxi training predictions are regenerated inside the outer training months with exp13’s three inner groups. As in exp13, those inner fits reuse outer-fold target encodings. All candidate scores use the provided held-out n.

The recreated exp13 baseline matches p_log exactly and p_sse to a maximum absolute probability difference of **6.22×10⁻¹⁵**. This also checks feature ordering and target-encoding precision. The old partial evaluator was replaced because stacking OOF predictions from other folds can expose the current held-out months to its training features. The old ADS-B duration calculation also assumed nanoseconds for microsecond timestamps; rebuilt features convert units explicitly. No results from the aborted run were accepted.

Error is concentrated: the largest 0.1% of rows contribute 32.9% of baseline SSE; the largest 1% contribute 61.2%. With fixed n, using the true copy flag still leaves 12.453 billion seconds² of SSE (39.7% of baseline). Restricting predictions to the interval between n and g has a best possible SSE floor of 6.691 billion (21.3%). Some normal labels are many hours long and cannot be repaired solely by copying probabilities. These diagnostics do not change or censor the requested scoring rows.

The fallback join can associate a different aircraft after stand reuse, and its airline grouping uses a callsign prefix rather than a verified handler. The test months’ copy policy could change. Confidence intervals and all-fold/seed evidence support a modest signal; they do not establish 2026 gain or a definitive recording-process explanation. The research examined 25 added-feature/control variants, a reproduced baseline, and 25 fixed half blends; all results are retained, including failures. LightGBM, OpenMP and BLAS were limited to four threads. Observed evaluator peak RSS was below 4 GB, below the 8 GB limit; the entire local session took under one hour.

**Saved deliverables.**

- [rome_validated_new_features.parquet](rome_validated_new_features.parquet): 187,603 unique MVT_IDs, 18 NM-gated new features, 160,704 2025 OOF probabilities and 26,899 2026 full-fit probabilities. `p_new` equals `p_sse_new`; `p_new_blend` is the fixed 50:50 blend with `p_sse_baseline`. `p_log_new` is the binary component.
- [rome_stand_new_features.parquet](rome_stand_new_features.parquet): the same rows and probability provenance for the unrestricted 18-field stand-and-airline set.
- `fold`, `probability_source` and `validation_eligible` document provenance. The 14 excluded 2025 labels also receive genuine held-out-month predictions, but were not scored or trained on. The exported feature files contain no departure BLOCK, y or departure copy labels.
- [all_candidate_summary.csv](all_candidate_summary.csv), [all_candidate_fold_metrics.csv](all_candidate_fold_metrics.csv), [winner_subgroups.csv](winner_subgroups.csv), [seed_sensitivity_summary.csv](seed_sensitivity_summary.csv) and [paired_week_bootstrap.csv](paired_week_bootstrap.csv) contain detailed evidence.
- `release_models/` contains locally saved full-fit binary models, SSE corrections and normal-taxi models. Audit JSON files accompany each export; [final_validation.json](final_validation.json) lists qualifying results.

The SSE correction model is an additive raw-logit correction: sigmoid(binary-model raw score + correction-model raw score), with the sigmoid input clipped to ±35 as in the evaluator. A new standalone normal-taxi fit was not substituted in any validation comparison.

**Reproduction.** Run from this directory using the supplied Python environment; all outputs remain here. The raw sources are read-only. Cached fold features and normal-taxi training predictions can be reused; delete `fold_feature_cache/` inside this directory to force their rebuild.

```sh
PRC_RESEARCH_PYTHON="<project_root>/.venv/bin/python"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
"$PRC_RESEARCH_PYTHON" build_rome_features.py
"$PRC_RESEARCH_PYTHON" build_extra_features.py
"$PRC_RESEARCH_PYTHON" build_geo_features.py
"$PRC_RESEARCH_PYTHON" evaluate_rome_features.py --sets base,availability,clock_rollover,tail_history,tail_arrival,stand_arrival_interactions,stand_neighbors,handler_peers,stand_position,all_new --out-prefix rome
"$PRC_RESEARCH_PYTHON" evaluate_rome_features.py --sets nm_id_order,destination_arrival,arrival_fallbacks,callsign_shape,dep_handler_peers,ads_takeoff_timing,clock_fallbacks,expanded_all --out-prefix extra
"$PRC_RESEARCH_PYTHON" evaluate_rome_features.py --sets geo_stand_consistency,clock_dates,clock_schedule,fallback_geo --out-prefix ablation
"$PRC_RESEARCH_PYTHON" evaluate_rome_features.py --sets fallback_stand_only,fallback_compact,fallback_stand_dates,fallback_nm_gated --out-prefix compact
"$PRC_RESEARCH_PYTHON" evaluate_fixed_ensembles.py
"$PRC_RESEARCH_PYTHON" summarize_research.py
"$PRC_RESEARCH_PYTHON" check_seed_sensitivity.py --set fallback_nm_gated
"$PRC_RESEARCH_PYTHON" diagnose_features.py
"$PRC_RESEARCH_PYTHON" diagnose_winner.py
"$PRC_RESEARCH_PYTHON" export_rome_features.py --model fallback_nm_gated_sse --prefix compact --with-baseline
"$PRC_RESEARCH_PYTHON" export_rome_features.py --model fallback_stand_only_sse --prefix compact --output rome_stand_new_features.parquet
"$PRC_RESEARCH_PYTHON" validate_exports.py
"$PRC_RESEARCH_PYTHON" write_report.py
```

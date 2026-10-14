# PRC 2026 Taxi-Out: Evidence Review and V9 Design

## Executive decision

V8 did not improve because its new timestamp-mixture model was never used in the submitted predictions. Its four-fold gate correctly rejected the candidate: the mixture improved April and October but failed badly in January and July. The final V8 parquet therefore used the V7 method, retrained from scratch. The public change from 295.8242 to 296.0774—0.2532 seconds worse—is consistent with CatBoost GPU training variance, not evidence about the rejected timestamp idea.

The next submission should not be a broader rebuild, a larger tree ensemble, or a deep sequence model. The clearest remaining error concentration is much narrower: the 1.5% of ranking rows with no usable AOBT proxy, especially high-risk Rome rows and a smaller Paris segment. These rows are rare, but extreme target misses make them disproportionately important under RMSE.

V9 therefore keeps the V7 finite-AOBT predictor unchanged and adds one conservative overlay:

1. Fit a season-local CatBoost regression directly on **all** historical missing-AOBT targets, including the extreme labels.
2. Predict the conditional mean required by squared-error loss, rather than assigning one of several timestamp explanations.
3. Activate the overlay only when its missing-row prediction exceeds 3,000 seconds.
4. Blend 30% of that prediction with 70% of the proven V7 baseline.
5. Require strictly lower full-fold squared error in January, April, July, and October before enabling the overlay.

In exact outer-month tests, this changed pooled RMSE from 281.254 to 278.746, a 2.508-second improvement. Every evaluation month improved. The result is strong enough to justify a new submission, while still being treated as a validation estimate rather than a guaranteed leaderboard gain.

## Competition and metric constraints

The official data contain 4,167,797 movements across ten European airports. For ranking departures, `BLOCK_TIME` and `TAXITIME` are blanked; the task is to predict taxi-out time for January and July 2026. Ranking is by RMSE.[^1][^2] The official documentation also warns that real operational data contain inconsistencies introduced by source matching and processing.[^2] That warning matters here: the largest observed errors look like data-source or timestamp-alignment failures, not ordinary congestion alone.

RMSE makes the optimal point prediction the conditional mean. It also means a tiny number of catastrophic misses can dominate the score. A method that modestly improves common flights but mishandles a handful of 20–80 thousand-second labels can lose overall. This is why full, uncapped fold evaluation is mandatory even when models use clipped labels for stable fitting.

The public leaderboard currently shows a best score near 245, well below this pipeline's 295–296 range.[^3] That establishes that substantial headroom exists, but it does **not** reveal which methods produce the gap. No architecture should be inferred from leaderboard positions alone.

## Evidence reconstructed from V8

The uploaded result record reports a successful 344,841-row submission with public RMSE 296.0774.[^4] The V8 audit manifest shows that the timestamp experts failed their acceptance rule and that the final prediction method was the V7 fallback.[^5]

The score history is:

| Version | Public RMSE | Change from prior |
|---|---:|---:|
| V4 | 303.1095 | — |
| V5 | 297.5078 | -5.6017 |
| V6 | 296.0464 | -1.4614 |
| V7 | 295.8242 | -0.2222 |
| V8 | 296.0774 | +0.2532 |

V5–V7 extracted most of the robust gain available from the current tree-and-proxy design. V8's new candidate combined three explanations for missing AOBT: ordinary taxi time, the schedule-derived duration, and ordinary duration plus one day. A CatBoost classifier supplied mixture probabilities. Its outer-fold results were:

| Holdout | V7 baseline | V8 candidate | Candidate gain |
|---|---:|---:|---:|
| January | 348.899 | 354.790 | -5.892 |
| April | 213.267 | 207.889 | +5.378 |
| July | 312.873 | 368.796 | -55.923 |
| October | 237.194 | 229.592 | +7.602 |
| Pooled | 281.254 | 298.022 | -16.768 |

The failure is structural, not a small tuning miss. The classifier learned timestamp regimes whose frequencies change sharply by season. Its soft probabilities also produced poor squared-error estimates when a rare very large outcome was plausible. Classification of the nearest explanation optimizes class likelihood; the competition needs an expected target under squared error.

## Data diagnosis

### The target and proxy

Across the 2,085,047 training departures, the target exactly equals movement time minus block time. The third AOBT field supplies a proxy on 98.9% of training rows and 98.47% of ranking rows. On finite training rows, the raw proxy has RMSE 384.85 seconds and MAE 238.06 seconds. It is informative but systematically noisy: the residual `target - proxy` equals reported AOBT minus the true block time.

The residual distribution explains why the V7 hybrid works. About 53.8% of finite rows have an absolute residual of 60–300 seconds, while 23.1% fall between 300 and 900 seconds. The first group contributes only 10.8% of finite-proxy squared error; the second contributes 38.1%. A residual model can correct these broad reporting offsets without discarding the high-value proxy.

Airport differences are material. The raw AOBT-proxy residual RMSE is approximately 255 seconds at Frankfurt, 276 at Madrid, 311 at Barcelona, 330 at Amsterdam, 380 at Paris, 419 at Heathrow, 531 at Istanbul, and 557 at Rome. This supports the existing airport, stand, runway, and interaction features and argues against one global correction.

### Missing AOBT is a small but dominant regime

In the V8 out-of-fold audit, finite-proxy and missing-proxy rows behave very differently:

| Holdout | Finite rows | Finite RMSE | Missing rows | Missing RMSE |
|---|---:|---:|---:|---:|
| January | 152,271 | 211.5 | 1,435 | 2,879.5 |
| April | 174,203 | 194.6 | 1,085 | 1,127.0 |
| July | 186,775 | 254.7 | 3,938 | 1,290.3 |
| October | 183,761 | 216.0 | 1,913 | 989.9 |

Only 0.6–2.1% of a fold is missing AOBT, yet those rows can determine the score. Pooled over the four folds:

| Tail definition | Rows | Share of all rows | Share of squared error |
|---|---:|---:|---:|
| Target > 1,800 s | 26,212 | 3.72% | 58.35% |
| Target > 3,600 s | 1,464 | 0.21% | 42.07% |
| Target > 7,200 s | 219 | 0.031% | 33.19% |
| Target > 10,000 s | 105 | 0.015% | 27.78% |
| Target > 20,000 s | 32 | 0.005% | 21.61% |

The top 1% of absolute errors account for 60.0% of all squared error; the top 0.1% account for 44.6%. This is the decisive metric fact.

Historical training contains 584 targets above 7,200 seconds. Of these, 480 are at Rome, 37 at Heathrow, 37 at Paris, and 21 at Istanbul. Missing AOBT covers 82.4% of these extreme cases. Among the extreme rows, the schedule-derived duration is the closest timestamp source 511 times. That supports using schedule information as a feature and as a narrowly validated rule, but not copying it indiscriminately: thresholds that helped April and October hurt January and July, and direct schedule rules outside Rome were generally damaging.

The current Rome repair is correspondingly narrow: missing AOBT, airport `LIRF`, and movement-minus-schedule greater than 14,000 seconds. It fires on only 43 ranking rows. Lowering this threshold did not improve all folds.

### Error concentration by airport

The baseline's pooled squared error is led by:

| Airport | Baseline RMSE | Share of total squared error |
|---|---:|---:|
| LIRF | 557.5 | 30.47% |
| LFPG | 431.2 | 26.80% |
| LTFM | 258.0 | 11.08% |
| EGLL | 249.3 | 9.03% |

This does not imply training four independent airport models. Earlier airport specialists improved small matched tests but lost their advantage at full capacity. It does imply that validation reports must expose airport-by-missingness squared error; aggregate RMSE alone can conceal an unacceptable Rome or Paris failure.

## External evidence and implications

Operational research consistently separates nominal taxi time from congestion-related delay. EUROCONTROL's additional taxi-out methodology estimates an unimpeded time at runway–stand level, using a median over unimpeded flights where sufficient observations exist.[^6] The A-CDM specification similarly treats runway–stand averages as a baseline and permits more complex estimates using aircraft, stand, runway, weather, and traffic-density factors. It also prioritizes the most accurate event source when multiple sources are available.[^7]

MITRE's surveillance study compared a uniform flow model with a split model that adds queue delay to nominal taxi time. Queue position, recent taxi observations, departure rate, and arrival rate were important; the split formulation helped under queue conditions, although the uniform model was more consistent overall.[^8] A recent taxi-out study likewise found arrival and departure queue variables dominant and reported that a stacked ensemble slightly outperformed a phased model on its own airport data.[^9] These studies support the current runway/stand baseline plus traffic-state features. They do not justify transplanting published RMSE values: airport, sensor, horizon, target construction, and sample sizes differ.

CatBoost remains a sensible tabular engine because it directly handles categorical features and supports RMSE optimization on GPU.[^10][^11] A Set Transformer could represent the unordered set of nearby movements through attention,[^12] and a CNN–GRU can learn a traffic sequence,[^13] but both require a carefully constructed causal neighborhood representation. The present evidence says that the immediate, validated problem is a rare missing-timestamp regime, not inadequate capacity on ordinary rows.

## Approaches compared

| Approach | Fit to observed data | Expected benefit | Main risk | Decision |
|---|---|---|---|---|
| Larger/deeper global CatBoost | Low | Small capacity gain | Prior depth-8 and full-capacity specialists failed; tails remain diluted | Reject for V9 |
| Hierarchical target encoding by airport/stand/runway/operator | Low | Stable group corrections | Direct test was much worse than baseline in all four folds, even at 5% blend | Reject |
| Timestamp-explanation classifier | Medium | Can identify day-offset cases | Strong seasonal instability; optimizes class labels, not conditional mean | Reject |
| Hard schedule repair expansion | Medium | Large gain when a timestamp is correct | False positives are catastrophic; no broader threshold won all folds | Keep only existing Rome rule |
| Missing-AOBT expected-value regression | High | Directly targets rare RMSE-dominant regime | Can overreact to extremes | Adopt with gate, blend, and four-fold acceptance |
| Queue-aware set/sequence model | Medium, longer term | Could improve finite rows using relational traffic state | More engineering and leakage risk; no current ablation proving need | Research after V9 |
| Stacked heterogeneous ensemble | Medium | Reduces model-specific variance | Without genuinely different inputs, correlated models add cost more than signal | Defer until a new representation exists |

The hierarchical estimator was tested rather than rejected on intuition. Group-smoothed residual estimates based on airport, stand, runway, operator, aircraft, flight prefix, and hour produced fold RMSEs around 326–411 seconds on finite rows, versus roughly 195–255 for the V7 baseline. Even a 5% blend worsened every fold.

## V9 architecture

### Layer 1: preserved V7 baseline

The baseline remains:

- a global direct CatBoost trained on ordinary targets up to 7,200 seconds;
- season-local residual CatBoost models around the AOBT proxy;
- a 50/50 direct–residual blend for ordinary finite proxies;
- uncapped residual handling for finite proxies above 10,000 seconds;
- direct fallback for missing or ambiguous proxies;
- the existing Rome schedule repair above 14,000 seconds.

Keeping this layer frozen matters. V9's evidence is about missing AOBT, so finite-AOBT rows should not be exposed to another global retune.

### Layer 2: missing-AOBT conditional-mean model

For each target month, train on historical missing-AOBT rows within a circular two-month seasonal radius. Unlike the ordinary direct model, retain all nonnegative targets, including extreme values. Use timestamp gaps, their missingness indicators, movement-time calendar features, airport traffic state observable at movement time, and categorical airport/stand/runway/aircraft/operator features. Exclude the unavailable target and do not manufacture AOBT-derived interval features.

Use three CPU CatBoost regressors with 700 trees, depth 7, learning rate 0.035, and L2 regularization 20. CPU is deliberate: the rare-regime model is small, and CPU training is reproducible while the main models use Colab GPU.

For a missing-AOBT row with baseline prediction \(b\) and ensemble prediction \(m\):

\[
\hat y =
\begin{cases}
0.70b + 0.30m, & m > 3000 \\
b, & \text{otherwise.}
\end{cases}
\]

This is not a claim that 3,000 seconds is a universal operational boundary. It is a fixed deployment gate selected from the current development evidence to isolate the high-leverage tail. Future changes must be tested on new folds rather than repeatedly tuned on these four.

### Validation guard

For January, April, July, and October outer folds, exclude the entire holdout month from all candidate-model training. Evaluate every target without clipping. Enable the overlay only if candidate SSE is strictly lower in each fold and pooled SSE is lower. Save row-level OOF predictions and airport/missingness segment totals in the audit bundle.

The observed result is:

| Holdout | Baseline RMSE | V9 RMSE | Gain | SSE reduction |
|---|---:|---:|---:|---:|
| January | 348.899 | 347.857 | +1.042 | 111,564,722 |
| April | 213.267 | 209.437 | +3.830 | 283,763,095 |
| July | 312.873 | 310.875 | +1.998 | 237,693,736 |
| October | 237.194 | 233.100 | +4.094 | 357,508,652 |
| Pooled | 281.254 | 278.746 | +2.508 | 990,530,205 |

The improvement is concentrated where intended, primarily Rome and secondarily Paris. The overlay does not need to improve the average ordinary flight; it needs to reduce expected squared loss on a small, dangerous subset without creating new catastrophic misses.

## Notebook and submission protocol

The accompanying `PRC_2026_Taxi_Out_Submission_v9.ipynb` is a standalone Colab GPU notebook. It uploads and verifies the official dataset zip, rebuilds features, runs the four outer folds, trains the frozen V7 production baseline, validates and conditionally enables the missing-AOBT overlay, verifies exact template order and schema, and downloads both the submission parquet and an audit zip.

The first run should leave validation enabled. The expected output is `peaceful-bridge_v9.parquet`, with exactly the official IDs and the two required columns. The notebook never uploads to the competition service. Review `v9_validation.csv` and `run_manifest.json` before submission. If any fold fails the acceptance rule, the notebook automatically exports the V7-method fallback under the V9 filename and records that fact.

Because GPU CatBoost is not bit-for-bit deterministic, public RMSE may vary slightly even when the overlay is rejected. A leaderboard change smaller than the known run-to-run variation should not be attributed to the new model without audit confirmation.

## Risks and next experiments

The biggest limitation is distribution shift between 2025 training and January/July 2026. Missing-AOBT rates and the relationship between schedule gaps and targets vary by month, especially at Rome. Conservative blending mitigates but does not remove this risk.

The extreme labels may represent multiple mechanisms: genuine long surface times, cross-day timestamp offsets, flight-record matching defects, or source-priority inconsistencies. The available columns do not reliably identify the mechanism for each ranking row. Under RMSE, conditional-mean regression is the correct compromise, but individual predictions can still appear operationally implausible.

After one V9 submission, the next research sequence should be:

1. **Repeatability test:** rerun identical V9 training with fixed CPU overlay and multiple GPU baseline seeds. Measure public-score variance before interpreting changes below roughly 0.3 seconds.
2. **Out-of-year pseudo-ranking:** if more years or later truth become available, freeze the 3,000/0.30 gate and test it without retuning.
3. **Causal neighborhood representation:** build, for each departure, the last 10–20 movements as a set with phase, runway, time gap, and airport. Compare a small Set Transformer with CatBoost on identical outer folds. This targets the queue information emphasized in operational studies without using future labels.
4. **Two-part tail model:** estimate both the probability of a target above 7,200 seconds and its conditional magnitude, then combine them into an expected value. Accept it only if it beats the simpler V9 regressor in every untouched fold.
5. **Data-source consistency features:** add explicit disagreement features among AOBT, LOBT, EOBT, IOBT, schedule, and arrival timestamps. Avoid hard repairs unless a rule survives all seasonal folds.

The correct strategic change is therefore not “more model.” It is to align the model and validation with the actual loss concentration: preserve the strong proxy model for 98.5% of ranking rows, and model the rare missing-timestamp conditional mean with enough restraint that one unstable seasonal regime cannot erase the gain.

## Sources

[^1]: PRC Data Challenge 2026, [challenge overview](https://prc-data-challenge-2026.netlify.app/).
[^2]: PRC Data Challenge 2026, [data description](https://prc-data-challenge-2026.netlify.app/data.html).
[^3]: OpenSky Network, [PRC 2026 public leaderboard API](https://datacomp.opensky-network.org/api/competitions/bb3693e1-26bc-4a9e-8619-4fe78b4eab0c/leaderboard).
[^4]: Uploaded evaluation record, `peaceful-bridge_v8.parquet_result.json`.
[^5]: Uploaded V8 evidence bundle, `peaceful-bridge_v8_audit.zip`, and submitted notebook, `PRC_2026_Taxi_Out_Submission_v8.ipynb`.
[^6]: EUROCONTROL Performance Review Unit, [Additional Taxi-Out Time Performance Indicator](https://ansperformance.eu/library/pru-tx-out-pi.pdf).
[^7]: EUROCONTROL, [Airport Collaborative Decision-Making Specification, Edition 1.0](https://www.eurocontrol.int/sites/default/files/2024-07/eurocontrol-draft-specification-acdm-ed1-0.pdf).
[^8]: MITRE, [Improving Departure Taxi Time Predictions Using ASDE-X Surveillance Data](https://www.mitre.org/sites/default/files/pdf/11_0194.pdf), 2011.
[^9]: *Scientific Reports*, [Interpretable Taxi-Out Time Prediction of Departure Flights Using Stacking Ensemble Learning and SHAP Analysis](https://www.nature.com/articles/s41598-026-40898-5), 2026.
[^10]: CatBoost documentation, [Categorical features](https://catboost.ai/docs/en/features/categorical-features).
[^11]: CatBoost documentation, [Regression objectives and metrics](https://catboost.ai/docs/en/concepts/loss-functions-regression) and [GPU training](https://catboost.ai/docs/en/features/training-on-gpu).
[^12]: Lee et al., [Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks](https://proceedings.mlr.press/v97/lee19d.html), ICML 2019.
[^13]: *Aerospace*, [Airport Taxi-Out Time Prediction Based on CNN–GRU](https://www.mdpi.com/2226-4310/11/4/261), 2024.

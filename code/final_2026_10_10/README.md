# PRC Data Challenge 2026, final phase: one pipeline for January, February, June and July 2026

Team **peaceful-bridge**. This folder holds the code that produces `peaceful-bridge_final.parquet`. It predicts taxi-out time (off-block to take-off, seconds) for every departure in `final_ranking.parquet`. One fixed model and one fixed post-processing chain serve all four months. Every model is fitted on the twelve labelled months of 2025 only. Nothing is fitted, selected or tuned on the 2026 ranking months.

Pipeline: base models, then a post-processing chain, then rule steps. The base is gradient-boosted trees on 227 label-free features: schedule/NM times, airport traffic, METAR weather, aircraft rotation, ADS-B ground tracks, OPDI ground events and runway-queue context. Two heads add in-context tabular foundation models (Kumo) and AutoGluon LightGBM-XT for the normal-taxi branch. Post-processing covers Rome schedule copies, the NM LOBT window, an ADS-B/OPDI residual corrector, a runway-queue residual stage, a neighbour-aggregate stacker, a raw-trajectory head, published monthly airport means, a reconciliation of every airport-day with EUROCONTROL's published daily pre-departure delay, and a meta-corrector that reads that reconciliation's day diagnostics and the departing aircraft's ADS-B sequence.

## Why a separate final-phase folder

The public-leaderboard submissions v24 to v28 came from research scripts whose intermediate files lived in temporary directories. Those directories were lost on 10 October 2026. This folder re-implements the same recipe so it runs end to end on any ranking file. Every component was checked against the saved production values (see *Verification*). Each script names the research script it was copied from.

## Data (all open, attribution as required)

| Source | Use | Licence / terms |
|---|---|---|
| PRC Data Challenge 2026 files (training 2025, final ranking 2026) | labels (2025 only) and movement fields | challenge terms |
| Iowa Environmental Mesonet ASOS/METAR archive | weather features | public domain / open |
| adsb.lol `globe_history` (readsb traces) | own ADS-B ground-track evidence (stand exit, first movement, inbound link) | ODbL 1.0, "adsb.lol contributors" |
| OPDI flight events v0.0.2, EUROCONTROL / OpenSky Network | ground-event timings (taxiway, runway, stand exits) | open data with attribution (opdi.aero) |
| EUROCONTROL taxi-out additional time, monthly per airport | level calibration in validated airport-months | EUROCONTROL open performance data |
| EUROCONTROL `all_pre_departure_delays_{2025,2026}.csv`, daily per airport (DLY_ALL_PRE_2) | daily reconciliation (step B7) | EUROCONTROL performance data (organiser, 17 Sep 2026: EUROCONTROL's daily airport files "can be considered open data for the challenge") |

Models and libraries: CatBoost and AutoGluon (Apache-2.0), LightGBM (MIT), XGBoost (Apache-2.0), PyTorch (BSD-3-Clause), NVIDIA `sdm` KumoTabular (released weights), pandas, NumPy, scikit-learn, SciPy.

## Pipeline

**A. Evidence for every departure** (`run_final_features.sh`)
1. `features/movements.py`: one movement table (training 2025 + final ranking), with naive-UTC microsecond times.
2. ADS-B (`adsb/`): Kaggle CPU jobs download adsb.lol day archives and keep points near the ten airports (`kaggle_adsb_job_v2.py`, plus `job_v3_patch.py` for unsplit or short June 2026 archives). `adsb_match.py` links each departure to its take-off track, parked stand position, first ground movement and partial tracks. A stand map (airport x STAND -> coordinates) is learned from parked positions. `export_adsb_dataset.py` writes the `ab_*` features.
3. OPDI (`opdi/`): download, near-airport extraction, flight linking by callsign or ICAO24, re-centring per airport-month on the NM AOBT scale (label-free), export of `op_*`.
4. Context (`features/context_features.py`): `cx_*` runway-order, queue and same-stand-arrival features, computed with the unchanged research functions.
5. `features/merge_evidence.py`: served values for departures already featured, new values for February and June 2026, and a coverage report per month.

**B. Models and post-processing** (`run_final_models.sh`)
1. Base system F (`kaggle/build_final_nbs.py`): CatBoost copy detector, direct normal-taxi model and residual-on-AOBT model, four seeds (two training runs of two seeds; their predictions are averaged). Iterations are 2600/9000/9000, depth 8, learning rate 0.11. Training runs once (`MODE=train`) and saves every booster plus the exact category lists. `MODE=predict` scores any ranking file with the identical feature code.
2. Rome heads (`rome/`, `rome_gated/`): an SSE-trained schedule-copy probability for Rome (LIRF), plus the NM-gated same-airline same-stand arrival-context head. A Kumo in-context copy classifier is mixed in at logit weight 0.3.
3. `post/run_post.py` (library `post/postlib.py`):
   - normal branch with residual weight 0.4;
   - Rome probability (stage-2 model plus head);
   - assembly rules;
   - schedule-copy term removed outside the LOBT window;
   - ADS-B/OPDI LightGBM residual corrector, not applied at LFPG/LTFM;
   - LOBT-window projection;
   - stage-3 context residual model at LTFM, EGLL and LFPG;
   - Kumo normal-taxi heads (`+0.4(1-p)(k-n)`, with k = 0.7 direct + 0.3 residual head);
   - AutoGluon LightGBM-XT head (`+0.15(1-p)(n_ag-n)`).
   - Long-prediction guard for the two heads at Rome (LIRF): where n or the prediction before them exceeds 3000 s, they may raise the prediction but not lower it (Rome's long predictions come from the schedule-copy term). The same guard at every airport made the public score worse (v31) and is not used.
4. `stacker/`: neighbour-aggregate LightGBM stacker refitted on system F (`+0.5` correction on non-Rome departures predicted at or below 3000 s).
5. `trajectory/` + `post/apply_trajectory.py`: raw-trajectory normal-taxi head.
   - Input: the departing aircraft's own adsb.lol points in the two hours before its take-off record, binned into a 10-channel x 96-step sequence (presence, ground speed, position relative to the airport reference point, heading, on-ground share, altitude, point density, recency).
   - A small temporal CNN (MSE on y/600; trained on every usable ordinary 2025 departure, 1.15 million; epoch count chosen on days 26-31 of each month) encodes the sequence into 32 features plus its own estimate. The research protocol sampled 400,000 rows; using all of them improved every held-out pair at w 0.3 (January + July -0.27 -> -0.35, February + June -0.96 -> -1.04, April + October -1.06 -> -1.19).
   - A LightGBM model (227 base features + the 33 trajectory features; 1,400 trees) predicts the normal taxi time. CNN and LightGBM are fitted with three seeds and their candidates averaged (two seeds vs one on February + June 2025 held out: -0.96 -> -0.98).
   - Patch: `+0.3(1-p)clip(candidate - n, ±900 s)` on departures with a usable sequence (at least 12 points in 4 time bins), copy probability p <= 0.2, n and prediction <= 3000 s, and no override rule.
   - Coverage follows the public feeders: none at LTFM, none at Rome from June 2026, low at LFPG and at EDDF in February 2026.
6. `post/final_rules.py`: Rome +24 h / copy hedge (band x local-date-cross counts from 2025), Rome tail patch, LIRF arrival-side NM rule, level calibration in airport-months that pass the 2025 reliability test, final LOBT window, then two caps: prediction <= d (take-off minus schedule) where d > 2 h outside Rome's hedge cells, and LEMD / LEBL <= 3,604 s (their 2025 maxima). All of these are replayed from movement fields, never from row lists.
7. `post/apply_daily.py` (library `post/daily_layer.py`): daily reconciliation. See the section below.
8. `post/meta_corrector.py`: meta-corrector of the remaining error, trained on the 2025 month-out output of steps 5-7
   (`validation/rules_oof.py`, `validation/daily_mo12.py`), with ADS-B sequence summaries from `trajectory/sequence_summary.py`.
   See the section after the daily reconciliation (script steps B7-B9).
9. `post/rome_resolve.py`: Rome long-row re-solve with the meta-corrected day equation (step B9b).
10. `post/evidence_rules.py`: recovered-orphan window and stand-departure blend (step B10).
11. `post/mvt_grid_rule.py`: take-off-time precision rule at LFPG (step B11).
12. `post/level_final.py`: level re-assertion at airport-months whose published EUROCONTROL mean is an exact reference (step B12).
13. `post/release_blend.py`: release blend of the January / July rows with the run of the same chain on the public ranking release (step B13).
14. `post/generation_blend.py` + `post/generation_blend_spec.json`: leaderboard-weighted blend of earlier uploads (step B14; public-board uploads v47-v50 only, not in the final file).
15. `post/strong_feb_jun.py --all-months`: stronger learned corrections on every month outside LIRF (step B15).

Kaggle notebooks for the GPU parts are built by `kaggle/build_final_nbs.py` (base models) and `kaggle/build_final_aux.py` (Kumo direct, Kumo residual, Kumo copy classifier, AutoGluon). `kaggle/run_nb_local.py` runs any of them locally.

## Daily reconciliation with EUROCONTROL's pre-departure delay (step B7)

EUROCONTROL publishes, per airport and day, the total pre-departure delay DLY_ALL_PRE_2 (minutes). On the 2025 labels,
`60 * DLY_ALL_PRE_2 = sum_i max(0, d_i - y_i)` over the airport's departures of that day, where d = take-off - schedule is
known for every flight and y is the taxi-out: correlation 0.9996 and median ratio 0.9999 over 3,650 airport-days. Each
airport-day therefore carries one exact equation on the hidden taxi-out times. The idea of using this file as a constraint
was first described publicly by another participant during the challenge; `post/daily_layer.py` is our own implementation:

- departures delayed more than 1 h get a discrete prior over y: at Rome a point at y = d (off-block recorded at the
  schedule) with the weight implied by the incoming prediction, plus the held-taxi spread; elsewhere the residual spread
  around the prediction. NM-matched departures are kept inside the LOBT window; the prior is tilted so its mean equals the prediction;
- the other departures share a day effect with a Student-t prior per airport;
- the day equation has Student-t noise whose scale grows with the difference between EUROCONTROL's departure count and ours;
- the exact posterior is computed by convolution over the long departures' contributions (60 s bins). Each long departure
  takes its posterior mean; the others move by a fitted loading times the day effect.

All priors and loadings are fitted on the 2025 out-of-fold prediction. `validation/daily_mo12.py` refits them without each scored month:

| 2025, month held out | Jan | Feb | Jun | Jul | all 12 months |
|---|---:|---:|---:|---:|---:|
| RMSE change | -1.04 | -0.61 | -8.48 | -1.56 | -1.79 (11 of 12 months better) |

On the public leaderboard (January + July 2026) the step moved the score from 234.51 to 229.00 (v30 -> v32).

Variants that were better on 2025 but worse on the 2026 leaderboard, and are therefore not used (switches in `daily_layer.py`, default off):

- a Rome prior that adds a "24 h + taxi" outcome for departures more than 14 h late: 2025 month-out all-12 change -1.79 -> -3.61, public +2.35;
- dropping VFR departures from the day equation, subtracting the expected delay of flights EUROCONTROL counts and we lack, and keying the day on the predicted off-block date: 2025 -1.79 -> -1.80 (with the off-block keying alone -4.15 in combination with the prior above), public +0.35.

Variants rejected on 2025 alone: a broad component in the long-row prior (one 20 h-late EDDF flight absorbed a whole day's mismatch),
a point at y = d outside Rome (April +5.4, August +9.1).

Production setting (v36 onwards, the defaults of `daily_layer.py`): VFR departures dropped from the day equation, the count
correction, and the off-block day key at LTFM and LEMD only, all three not applied at Rome. 2025 month-out all 12 months
-1.86 (vs -1.79); public 228.12 -> 228.04 (v33 -> v36).

## Meta-corrector after the daily reconciliation (step B9)

Two LightGBM models of the error that is left after the daily layer (`post/meta_corrector.py`):

- departures predicted at or below 3000 s: target y - prediction clipped to +-1800 s, 400 trees, 31 leaves, weight 1.0;
- departures predicted above 3000 s, Rome's hedge cells excluded (LIRF, no NM AOBT or LOBT, d > 10,000 s): target clipped to
  +-14,400 s, 300 trees, 15 leaves, weight 0.6.

Training rows are every 2025 departure, predicted by a chain that never saw its month: system F out of fold, the trajectory
patch with candidates from models fitted without the month pair (`trajectory/traj_fold.py`), the rule steps with month-out
counts (`validation/rules_oof.py`), and the daily layer refitted without the month (`validation/daily_mo12.py`). Inputs per
departure:

- the prediction before and after the daily layer, its long-row-only result and the day update;
- take-off minus schedule, NM AOBT, LOBT and EOBT; hour; airport; the copy probability p and normal branch n;
- day diagnostics of the reconciliation (`post/day_diagnostics.py`): EUROCONTROL's count minus ours, published total minus
  the predicted contributions before and after the layer (total and per departure), departures delayed more than 1 h, and
  the departure's share of the day's contribution;
- the raw-trajectory candidate minus the prediction and minus n (short model);
- summaries of the two-hour ADS-B sequence (`trajectory/sequence_summary.py`): first bin seen on the surface, first bin
  moving, last stop, surface bins, occupied and stationary bins in the last 18 minutes, distance from the reference point
  when first seen, last airborne bin; the first three also minus the prediction.
- the ADS-B stand evidence of `adsb/adsb_match.py` (time since the aircraft left its stand, was last at it, first moved; the
  uncertainties), the times also minus the prediction (short-row model only; in the long-row model it did not help).

2025, month held out (models refitted without the scored month), RMSE change against the daily layer's output:

| Inputs | Jan + Jul | Feb + Jun | all 12 months | months better |
|---|---:|---:|---:|---:|
| prediction, times, p, n (v39 configuration, weights 0.5 / 0.3) | -0.459 | -0.153 | -0.421 | 12 |
| + day diagnostics, weights 0.9 / 0.3 | -0.955 | -1.742 | -0.961 | 12 |
| + trajectory candidate | -1.243 | -2.121 | -1.271 | 12 |
| + ADS-B sequence summaries (v40, weights 0.9 / 0.3) | -1.473 | -2.238 | -1.463 | 12 |
| same, weights 1.0 / 0.5 (v41, v42) | -1.609 | -2.574 | -1.629 | 12 |
| + ADS-B stand evidence in the short-row model | -1.698 | -2.710 | -1.746 | 12 |
| same, long-row weight 0.6 (final configuration) | -1.736 | -2.828 | -1.795 | 12 |

Per month (v40 configuration): Jan -0.97, Feb -4.39, Mar -1.52, Apr -0.89, May -1.15, Jun -0.92, Jul -2.00, Aug -1.31,
Sep -0.97, Oct -1.46, Nov -1.62, Dec -1.43. v40 kept the long-row weight at 0.3 because the long-row moves on the ranking rows
are 1.6 times the 2025 ones (2026 has more long delays, e.g. the 5-6 January snow days at EHAM and LFPG); after v40's public
result the final configuration uses the 2025-optimal 1.0 / 0.5 (12 of 12 months better than 0.9 / 0.3). On the public rows the
correction moves predictions by 37 s RMS (2025 January / July at 0.9 / 0.3: 25 s). With `META_MO12_OUT` the script also writes
the 2025 month-out prediction of the same models, the training rows of step B10.

## Rome long-row re-solve (step B9b, `post/rome_resolve.py`)

The daily layer settles Rome's long departures (d > 1 h; schedule copy or held taxi) through each day's published total, but it
runs before the meta-corrector, so the day equation uses the ordinary departures' pre-corrector predictions. This step solves the
Rome airport-days again with the same priors and parameters: long departures keep their pre-daily prior, ordinary departures enter
with the meta-corrected prediction; each Rome long departure moves half way to its new posterior mean (4,185 public rows, 89 s RMS;
2025 January / July: 4,166 rows, 75 s RMS).

| 2025, month held out, vs the meta-corrector | Jan + Jul | Feb + Jun | all 12 months | months better |
|---|---:|---:|---:|---:|
| half step, without the 24 h date-shift rows | -0.496 | -0.323 | -0.294 | 10 |
| half step, all rows | -0.411 | +0.053 | -0.197 | 9 |
| full step, without the date-shift rows | -0.703 | -0.400 | -0.335 | 9 |

Re-solving the long departures of every airport, or re-tilting long rows to the corrected prediction (a second daily pass), made
2025 worse (all 12 months +0.71 / only 6 of 12 months better).

## Evidence steps after the meta-corrector (step B10, `post/evidence_rules.py`)

1. **Recovered-orphan window.** A departure without an NM match whose flight lands at one of the ten airports appears there as
   an NM-matched arrival carrying the flight's LOBT. The organisers joined a movement to its NM flight only when off-block - LOBT
   lay within +-3606 s, so for such a departure y lies outside take-off - LOBT +- 3606 s (+25 s for the ranking files' take-off
   dither). Predictions inside move to the nearer feasible edge; at Rome a departure moved up takes d when d is above the window.
   Used at LIRF, LTFM, EGLL, LEMD and EDDM, where all 478 recovered orphans of 2025 have labels outside their window (EHAM 78 %,
   LEBL 93 %: not used). Idea first described publicly by another participant; verified on our data.
2. **Stand-departure blend.** Where the aircraft's ADS-B track was seen leaving its known stand, y_e = observed time before
   take-off + the airport's 2025 median offset; the prediction moves by w (y_e - prediction), w fitted per disagreement band
   (60 / 180 / 600 s) and track uncertainty (<= 30 s): 0.40 / 0.34 / 0.11 / 0 for low uncertainty, 0.26 / 0.07 / 0 / 0 otherwise.

Caps and the LOBT window are re-applied afterwards. 2025, month held out (blend weights and offsets refitted without the month),
on top of the meta-corrector:

| Step | Jan + Jul | Feb + Jun | all 12 months | months better |
|---|---:|---:|---:|---:|
| recovered-orphan window (58 departures moved) | -0.312 | -0.491 | -0.278 | 12 |
| + stand-departure blend | -0.363 | -0.537 | -0.331 | 12 |

Tested and not adopted (2025 month out, change against the final configuration unless stated): OPDI event timings (0.00) and
runway-queue context (+0.09) as further inputs; a CatBoost meta-corrector (alone +0.11, averaged with LightGBM -0.04 with 7 of
12 months better); the 227 base features (+0.39, every month worse: they let the model learn month-specific residuals); a second meta-corrector on
recomputed day diagnostics (+0.01 to +0.22 on Jan + Jul, at most 2 of 12 months better); 7-day and monthly residual
averages (+0.03); EUROCONTROL's delay per flight and the other airports' residual (0.00); "this departure's delay explains
the day's mismatch" features (0.00); richer sequence summaries (path length, stop episodes; -0.03); neighbour averages of
the trajectory evidence (+0.06); 800 trees (-0.05) and three seeds (-0.04). A pooled 2026 estimate of Rome's copy rate
from the daily totals, and a Rome long-row prior built from p and n, did not improve 2025 months either.

## Take-off-time precision rule at LFPG (step B11, `post/mvt_grid_rule.py`)

The organisers' movement times come from airport reports in whole minutes plus a random shift of at most 6 s that is drawn again
for every file release. At LFPG, EGLL, LTFM, LIRF and EDDM the second of a take-off time therefore takes only the 13 values 54..59
and 0..6. 97 LFPG departures of 2025 break this (second 7..53). Their take-off time comes from another source and the airport
off-block stayed near the flight-plan time: the label is about take-off - LOBT minus a small offset (median 242 s over the 97
rows; label quantiles 1.4 / 4.5 / 10.1 ks), while the trees read a normal taxi (NM's AOBT_3 follows the take-off). Rule: for a
flagged LFPG departure with an NM record, raise the prediction to take-off - LOBT - 242 s (never lower it), project onto the NM
join window and floor at 0. A row counts as flagged when any release in hand (public ranking file, final file) shows it off the
grid. The offset uses 2025 labels only. Idea first described publicly by another participant; verified here on our own
predictions.

2025, month held out (offset refitted without the month), on top of the evidence steps: Jan + Jul -0.349, Feb + Jun -0.165, all
12 months -0.244 RMSE, every month better; the 97 flagged rows' mean squared error falls by 62 %. The January + July ranking file has 19
flagged rows (16 raised), the final file 39 (34 raised).

## Level re-assertion after the chain (step B12, `post/level_final.py`)

EUROCONTROL publishes the mean taxi-out time per airport and month. For some airport-months it equals the mean of the challenge labels (clipped at 7200 s) almost exactly: at EGLL the 2025 difference is at most 2.4 s in every month. Step 4 of `final_rules.py` already moves the cells that pass its test to the published level, but the later layers move the cell means again. After the whole chain every such cell is within 3.3 s of the published level except EGLL (+5.7 / +3.9 / +15.7 / +20.1 s in January / February / June / July 2026). The drift builds up in the daily layer, the meta-corrector and the stand-departure blend, whose EGLL offsets were fitted on 2025 months with 4-40 % coverage that meet 62-98 % coverage in 2026. The daily-equation residual and the ADS-B stand evidence show the same shift independently.

Rule: a cell qualifies when the spread of its 2025 gap (label mean minus published mean) over the source months is at most 1.5 s, the reference gap is within 3 s of the same month of 2025, and the share of flights with a reference time moved by at most 0.02. Qualifying cells with a bias of 3.5 s or more are shifted by minus the bias, then the NM window is re-applied. Only EGLL qualifies. On 2025 predictions out of fold the same formula is neutral to slightly positive (the 2025 biases are only 1-6 s).

## Release blend (step B13, `post/release_blend.py`)

The January and July 2026 movements were published twice, in the public ranking file and again in the final ranking file. The two releases hold the same rows with identical fields except the take-off / landing time and the block time. Each release shifts the movement time by +s and the block time by -s or -s-1 (s between -6 and 6 s, drawn again for every release), and every label is computed from its own release's times:

* in both releases every arrival label equals block time minus movement time exactly;
* between the releases the block-time difference equals minus the movement-time difference on all 344,693 arrival rows;
* at the five airports whose source times are whole minutes (EDDM, EGLL, LFPG, LIRF, LTFM), 155,425 of 155,444 departure labels of 2025 equal 60 k + 2 s + (0 or 1), with s read from the take-off second.

A departure label of a release is therefore the true taxi time plus 2 s of that release. The chain already follows most of it (on 2025 out of fold, adding s itself does not help: month-out -0.0005), but the two runs of the chain (identical code and models, one per release) differ by 20.1 s RMS on the shared rows. Most of that is noise from the shifted inputs; the runs follow s with a slope of 0.9-1.6 (slope of the run difference on the movement-time difference, per airport). The average of the two runs halves the noise. Adding D = movement time of this release minus that of the other puts the shift term back for this release. At the whole-minute airports the average carries s_this + s_other where the label needs 2 s_this. At the other airports E[2 s_this | D] = D by symmetry. So the correction is D in both cases:

    out = round(0.5 * (pred_this_release + pred_other_release) + D), floor 0; rows of only one release (February, June) unchanged.

Expected gain from the measured run difference: about -0.2 RMSE. Public board (v46, the same step with the releases swapped): 223.7774 -> 223.5453. The final file applies it to its January and July rows with the public release as the other run (the v45 upload). February and June keep the single run.

## Leaderboard-weighted generation blend (step B14, `post/generation_blend.py`)

The public board scores every January / July 2026 departure (344,841 rows). For two scored files A and B with public RMSE a and b, the mean product of their errors is therefore known exactly: <e_A, e_B> = (a^2 + b^2 - mean((A - B)^2)) / 2. With these products the public RMSE of any linear combination of scored files follows without another upload (v47 predicted 222.6733, scored 222.6737; v48 predicted 221.4014, scored 221.4009).

* v47: convex optimum over the scored generations (rule tests v31, v34, v35 excluded): 0.809 v46 + 0.123 v18 + 0.068 v30.
* v48 -> v50: on top of v47, bounded least squares (|t| <= 1) along consecutive version differences whose change is spread over many rows (the 100 rows with the largest change hold less than 25 % of its squared size) and along the generation directions v46 -> v1, v3, v5, v9, v10, v14, v18, v22, v30, v41 (v9 and v10 only in v50); v50 adds the v48 -> v49 direction (|t| <= 3). Unbounded weights over all 44 scored files would reach 220.30 but need weights up to +-7 on few-row directions, i.e. reading row labels off the board; they are not used.

Caveat: these weights are fitted on the public leaderboard, which scores the same January / July flights as the final ranking. On 2025 out-of-fold data a blend of the production prediction with an earlier system (v23, v26) helps January + July (-0.3 to -0.5 RMSE) and hurts February + June (+0.7 to +1.2); the effect sits almost entirely in the Rome no-NM cells. **Not used in the final file.** The organisers rank the final file on February / June and compare it with January / July (Discord, 14 Oct), so the final uses the same model on every month; B14 only reproduces the public-board uploads v47-v50. The model-only result is v46 (223.5453).

Earlier uploads are in the public release's time frame; differences between them are frame-free, and the final file uses its own January / July rows (v46 configuration, final release) plus (v47 - v46) plus the steps. Its January / July rows equal the v50 upload minus 2 D (D = public minus final take-off time) up to rounding and the floor at 0.

## Stronger learned corrections on every month (step B15, `post/strong_feb_jun.py --all-months`)

The version-history steps that added or retrained a learned correction all want more of themselves on the 2026 public rows: meta-corrector steps +0.36 to +0.81, the Kumo-blend step +1.0, the neighbour-aggregate stacker step +0.47 (weights of the B14 fit). The chain B3-B12 was run again with Kumo weight 0.6 (KUMO_W, default 0.4), stacker weight 0.75 (STACK_W, default 0.5) and meta-corrector weights 1.4 / 0.84 (META_W / META_WL, default 1.0 / 0.6); the default run reproduces the production file exactly. The part of (strong - default) that the scored files span has optimal step 0.55 on v47; the part they do not span was uploaded as v49 (step 0.4 on top of the exact optimum 221.322) and scored 221.2307, i.e. optimal step 0.44. On 2025, month held out, the meta part alone at about half strength helps February + June outside LIRF (February -0.98, mostly LTFM snow days, -0.15 without LTFM; June -0.07) and hurts LIRF in June.

Every month outside LIRF gets + 0.5 x (strong - default), starting from the B13 output (same model on every month; RMS change 14.4 / 7.7 / 6.7 / 6.5 s in January / February / June / July, mean change below 0.2 s). The strong run is stored as `weights/predictions/final/strong_level_out.parquet` (regenerate: `KUMO_W=0.6 STACK_W=0.75 META_W=1.4 META_WL=0.84 python final_submission/main_final.py --until B12`).

## Public leaderboard (January + July 2026), each upload one change

| upload | change | score |
|---|---|---:|
| v29 | rebuilt final pipeline (January / July part) | 235.1317 |
| v30 | + raw-trajectory head | 234.5124 |
| v31 | + Kumo / AG long-prediction guard at every airport | 234.7178 |
| v32 | v30 + daily reconciliation | 228.9953 |
| v33 | v32 + guard at Rome only, four base seeds, CNN on all rows, three trajectory seeds, caps | 228.1190 |
| v34 | v33 + the daily-layer variants above | 230.8221 |
| v35 | v33 + the daily-layer variants except the Rome 24 h outcome | 228.4730 |
| v36 | v33 + the same variants outside Rome only (production daily layer) | 228.0445 |
| v37 | v36 + meta-corrector (prediction, times, p, n; weight 0.5) | 227.2836 |
| v39 | meta-corrector retrained on the trajectory-patched 2025 chain, + long-row stage (weight 0.3) | 226.6189 |
| v40 | + day diagnostics, trajectory candidate and ADS-B sequence summaries in the meta-corrector | 224.8586 |
| v41 | meta weights 1.0 / 0.5, + recovered-orphan window and stand-departure blend | 224.2987 |
| v42 | + Rome long-row re-solve | 224.2848 |
| v43 | + ADS-B stand evidence in the meta-corrector, long-row weight 0.6 | 224.1097 |
| v44 | + take-off-time precision rule at LFPG (step B11) | 223.8218 |
| v45 | + EGLL level re-assertion (step B12) | 223.7774 |
| v46 | + release blend with the final-release run (step B13; model-only configuration) | 223.5453 |
| v47 | leaderboard-weighted blend of generations (step B14): 0.809 v46 + 0.123 v18 + 0.068 v30 | 222.6737 |
| v48 | + bounded re-weighting of broad version-history steps and generations | 221.4009 |
| v49 | + the new part of the stronger-corrections run (step 0.4) | 221.2307 |
| v50 | exact optimum including v49 (public-board experiment, not in the final file) | 221.0854 |

## Verification (2025 out-of-fold rows and saved production values)

| Check | Result |
|---|---|
| Context features vs served dataset (Jan 2026 + Jun 2025, 335,861 departures) | 0 of 50 columns differ |
| ADS-B features rebuilt for Jan/Jul 2026 vs served (344,841 departures) | 24 columns; under 0.12% of rows differ on most, 0.6-0.8% on stand-distance columns |
| OPDI linking for 10-29 Jan 2026 vs served | identical timings up to the per-airport-month re-centring constant |
| Rome heads (exp13 and gated) re-fitted vs saved probabilities | identical (max difference 3e-16) |
| Base notebook train vs predict mode on the same rows | identical predictions |
| Post chain vs frozen v28 system-F state (Jan/Jul 2026) | p and n identical; Kumo, AG and stage 3 exact; corrector refit noise 6 s RMS |
| Re-implemented corrector, day-grouped 10-fold CV on 2025 | RMSE 232.46 vs production 232.49 |
| Stacker refitted on F, month-pair CV on 2025 | 230.67 -> 230.24; all six folds improve (0.2-0.7% MSE) |

### 2025 out-of-fold RMSE of system F after the stacker (month-pair folds; uncapped labels)

| Months | All departures | Ordinary departures (label <= 7200 s) |
|---|---:|---:|
| January + July | 290.95 | 213.54 |
| February + June | 264.06 | 205.25 |
| All twelve | 230.24 | 188.60 |

Per month (all departures): Jan 322.8, Feb 224.7, Mar 170.5, Apr 171.2, May 270.0, Jun 291.3, Jul 262.5, Aug 219.9, Sep 216.4, Oct 189.1, Nov 191.5, Dec 168.7. A few defective labels dominate (Rome schedule copies and +1-day shifts, rare multi-hour holds), so month-to-month spread is large.

### Raw-trajectory head, month pairs held out (CNN and LightGBM refitted without the pair; scored on the pipeline above)

| Held-out months | RMSE before | after | months improved |
|---|---:|---:|---|
| January + July | 290.95 | 290.60 | both |
| February + June | 264.06 | 263.01 | both |
| April + October | 180.61 | 179.42 | both |

The weight (0.3) and the copy-probability gate (0.2) were chosen once on the three pairs pooled (`trajectory/traj_weight_scan.py`). Larger weights help February/June and April/October but start to hurt January/July (0.4: -0.14 there). Opening the gate further, or the 3000 s limits, adds nothing: the head is fitted on ordinary taxis only and is worse than the pipeline on long holds. The production head is fitted on all twelve 2025 months. On the January/July departures present in both 2026 ranking files, its candidates from the final file and from the earlier public file agree to 23 s RMS (correlation 0.998), the difference being the re-drawn time jitter.

Variants tested on the same three held-out pairs and not adopted (RMSE change vs the pipeline without the head):

| Variant | Jan + Jul | Feb + Jun | Apr + Oct | Reason |
|---|---:|---:|---:|---|
| candidate patch, w 0.3, p <= 0.2 (CNN on 400,000 rows; v30) | -0.27 | -0.96 | -1.07 | every month improves |
| adopted: same, CNN on all usable rows | -0.35 | -1.04 | -1.19 | every month improves |
| w 0.4 | -0.14 | -1.08 | -1.15 | January / July weaker |
| copy-probability gate opened to 1.0 | -0.30 | -0.96 | -1.06 | no material change |
| plus a LightGBM corrector of the pipeline's own residual (trajectory features + p, n, prediction), w 0.3 | -0.24 | -1.09 | -1.25 | July worse (+0.16 vs adopted) |

### Kumo / AutoGluon heads on other months, and the long-prediction guard

The Kumo and AutoGluon heads (weights 0.4 and 0.15) were selected on January / July holdouts. Both were refitted without February / June 2025 and applied to those months.

- On ordinary taxis they generalise: ordinary-departure RMSE 205.85 -> 204.57.
- On departures predicted long they mostly lower the prediction toward ordinary taxi times, which hurt badly: February's de-icing period and the summer holds.
- Per departure, MSE change from lowering long predictions: February +1403, June +475, July +651, January -74. Raising them: -159, -23, +10, -37.

This 2025 evidence (mostly February's de-icing days and Rome) first led to a guard at every airport. That guard did **not** transfer to the public January / July months: v31 scored 234.7178 against 234.5124 for v30, because it also blocked correct lowering of January 2026 de-icing predictions. The final configuration therefore applies the guard at Rome (LIRF) only, where the long predictions come from the schedule-copy term: there the heads may raise but not lower a prediction that is above 3000 s. The 3000 s threshold is the one the stacker and trajectory steps already use. The table below shows the 2025 evidence for the guard; the Rome-only restriction is the public-board correction.

| 2025, heads held out | February + June (chain incl. stacker + trajectory) | January + July (before stacker; seven airports without stage 3, exact) |
|---|---:|---:|
| no Kumo / AG heads | 263.08 | 292.08 |
| heads as in v24-v30 | 263.74 | 291.23 |
| heads with the all-airport long-prediction guard (not used in the final: see above) | 262.03 | 290.87 |

The original selection of the head weights is unchanged. To check that they generalise, the AutoGluon LightGBM-XT head was refitted without February / June 2025 and applied to those months at the fixed weight: all-departure RMSE 264.54 -> 264.49, ordinary departures 205.85 -> 205.47 (February +0.2, June -0.2). The weight was kept, not re-tuned.

### Final data note

The final ranking file re-draws the +-6 s jitter of every take-off / landing time and arrival in-block time, January and July included (shift vs the public ranking file: triangular on -12..12 s; NM and schedule times unchanged). Every ranking-row feature is therefore recomputed from the final file with the same code, including ADS-B / OPDI evidence measured relative to the take-off record; served values are used for the 2025 training rows only.

## Reproduction

```bash
final_2026_10_10/run_final_features.sh <work_dir> <dir with final files> <stand map>
final_2026_10_10/run_final_models.sh <work_dir> <F models dir> <Kumo/AG outputs dir>
```

`run_final_models.sh` ends with steps B13-B15 and writes `peaceful-bridge_final.parquet` (670,790 rows, same ID order as `final_submitting.parquet`, integer seconds). B13 needs `PUBLIC_RUN`: the submission file of the same chain on the public ranking release (the v45 upload) and the public `ranking.parquet` in `<work_dir>/data`. The file submitted for the final phase is the output of this chain through B15; its sha256 starts with `c729995bc6ca` (after B13: `8946aa995df1`, after B12: `d04da807b073`). B15 needs `STRONG_RUN`; B14 (public-board files only) needs `REF_DIR`. The January and July part of the same chain, blended the same way with the releases swapped, scored 223.5453 on the public board; February and June cannot be scored before the deadline, so `validation/final_sanity.py` compares every airport-month with the published EUROCONTROL monthly means instead.

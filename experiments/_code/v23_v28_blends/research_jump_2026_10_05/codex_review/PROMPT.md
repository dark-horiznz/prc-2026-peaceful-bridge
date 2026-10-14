Independent code review task (read-only review plus small diagnostic scripts; do NOT submit anything, do NOT touch Kaggle, any leaderboard or any network service, do NOT edit the reviewed files; write only into the current working directory, which is your output folder).

## Context
EUROCONTROL PRC Data Challenge 2026, team peaceful-bridge: predict departure taxi-out time (seconds) = takeoff - off-block for Jan+Jul 2026 departures (344,841 'ranking' rows) at 10 European airports, metric RMSE. Our best public file (score 241.87) is built by a multi-stage local pipeline on top of base-model outputs produced by a Kaggle notebook. Validation = Jan+Jul 2025 out-of-fold. Validation RMSE of the final blend 295.15. I want an independent reviewer to find BUGS, LEAKAGE (validation optimism) and VALIDATION-vs-RANKING PATH MISMATCHES that could be costing us on the public leaderboard.

## Files to review (project root `<project_root>`)
1. `research_leaps_2026_10_04/analysis/round3/build_round3_base.py` - main build (Kumo weight, copy-term removal under the LOBT window, ADS-B/OPDI corrector with day-grouped CV then refit for ranking rows, LOBT window clip). Imports from `research_leaps_2026_10_04/analysis/adsb/` (`corrector.py`, `corrector_cfg.py`, `v17_lib.py`).
2. `research_leaps_2026_10_04/analysis/round3/post_lirf_arrival.py`, `apply_level.py`, `level_calib.py`, `run_round3_on_base.sh`.
3. `research_gap_2026_10_04/rome/rome_integrate.py`, `rome_head.py`, `exp3_classifier.py`, `exp13_endtoend.py`.
4. `research_gap_2026_10_04/blend3.py`.
5. NEW pipeline about to be used: `research_jump_2026_10_05/post_v23.py` (12-month out-of-fold version of the round-3 build) and `research_jump_2026_10_05/assemble_v23.py` and `research_jump_2026_10_05/tail/tail_patch.py`. Review these with particular care.
6. Kaggle base notebook source extracted to text: `<scratch>` (features, training, assemble() of p*g+(1-p)*n, override rules, outputs).
Data used by these scripts exists locally (e.g. `<scratch>`; run dirs under `<scratch>` such as `v21run/`, `v21romer3/`, `v19romer3/`; `<scratch>` for OPDI matches and wrapper_test2; a test output of post_v23.py in `<scratch>`). Python: `<project_root>/.venv/bin/python` (use num_threads<=4; another heavy job may be running).

## What to check
- Ranking-row path vs validation path differences (features, eligibility masks, which rows are corrected, override rows, hedge rows, clip rules, Rome probability replacement, rounding, ordering/alignment by MVT_ID). Misalignment bugs (merges that reorder rows, `.loc` with duplicate ids, positional vs index confusion) are high priority.
- Leakage in validation (target encodings, tuning weights on the rows they are scored on, folds that leak).
- Features whose meaning differs between 2025 and 2026 (coverage changes, re-centring per month) used by the corrector.
- NaN handling, clipping, int32 rounding, tz/naive datetime mismatches, unit issues.
- Logic errors in assemble()/override rules vs their documented intent.
Write small diagnostic scripts that verify invariants where useful.

## Output
`REVIEW.md` in the current directory: findings ranked by expected impact, each with file:line, what is wrong, evidence (confirmed by a diagnostic or unambiguous in code, else marked hypothesis), suggested fix, rough impact; plus a short list of things checked and found clean. Keep runtime under ~90 minutes. Final message: top findings.

# Final submission

`python main_final.py` rebuilds `peaceful-bridge_final.parquet` (670,790 departures: January, February, June, July 2026) from the stored components and compares it with `../reference/peaceful-bridge_final.parquet`.

```bash
pip install -r ../requirements.txt
python main_final.py                 # all stages, about 15 minutes on a 10-core laptop
python main_final.py --from B9       # resume at a stage
```

The script links the files listed in `manifest.json` (stored in `../data` and `../weights`) into `../work/`, runs the stages below with the code in `../code/final_2026_10_10`, and writes `output/peaceful-bridge_final.parquet`.

## What the stages do

| stage | step | inputs |
|---|---|---|
| (stored) A | evidence per departure: ADS-B ground tracks (adsb.lol), OPDI events, runway and stand context, METAR, NM flight times | `data/derived/` |
| (stored) B1 | base models: CatBoost copy detector, direct taxi-out model and residual-on-AOBT model, four seeds (Kaggle GPU) | `weights/models/`, `weights/predictions/` |
| (stored) B2 | Rome copy-probability head | `weights/predictions/` |
| B3 | blend of base, Rome, Kumo and AutoGluon heads; corrector from ADS-B and OPDI evidence; Rome stage 2 | stored components |
| B4 | neighbour-aggregate stacker | stored 2025 out-of-fold predictions |
| B4b | raw-trajectory head: CNN and LightGBM on each aircraft's ADS-B sequence | stored trajectory outputs |
| B5 | rule steps: NM LOBT window, Rome date-shift and copy tails, caps | EUROCONTROL monthly means |
| B6 | daily reconciliation with EUROCONTROL's daily pre-departure delay (one exact equation per airport-day) | `data/external/eurocontrol/` |
| B7 | month-out 2025 chain that trains the meta-corrector (rules, then the daily layer, month by month) | stored fold predictions |
| B9 | meta-corrector (LightGBM) on day diagnostics, trajectory candidate and ADS-B sequence and stand evidence | B6, B7 outputs |
| B9b | second solve of Rome's day equations | B9 output |
| B10 | recovered-orphan window and stand-departure blend | B9b output |
| B11 | take-off-time precision rule at LFPG | final ranking file |
| B12 | level re-assertion at EGLL | published EUROCONTROL means |
| B13 | release blend: January / July rows averaged with the run of the same chain on the public ranking release, plus the take-off-time shift between the releases | `reference/peaceful-bridge_v45.parquet`, both ranking files |
| B14 | public-board experiments only (not in the final file): leaderboard-weighted blend of earlier uploads (`post/generation_blend.py`, weights in `post/generation_blend_spec.json`); its public file must equal the v50 upload | `reference/peaceful-bridge_v*.parquet`, both ranking files |
| B15 | every month outside LIRF, starting from the B13 output: + 0.5 x (strong run - default run), strong run = Kumo 0.6, stacker 0.75, meta 1.4 / 0.84 (`post/strong_feb_jun.py --all-months`) | `weights/predictions/final/strong_level_out.parquet` |

Every model and every fitted constant uses the twelve labelled months of 2025 only, except the B15 strength, which was chosen with the public leaderboard scores of our own uploads (and checked on 2025 out of fold).

## Rebuilding the stored parts

* Features: `code/final_2026_10_10/run_final_features.sh` (needs the competition files, adsb.lol extracts, OPDI files; see `../data/README.md`).
* Base models and heads: the Kaggle notebooks in `../kaggle_evidence/` (`prc-2026-final-train-f`, `-train-f2`, `-kumo-*`, `-ag`) with the datasets named in each `kernel-metadata.json`; their outputs are the files in `weights/predictions/`.
* Trajectory models: `code/final_2026_10_10/trajectory/`.

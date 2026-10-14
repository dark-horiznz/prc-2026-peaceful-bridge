# PRC Data Challenge 2026: taxi-out time prediction (team peaceful-bridge)

Predict the taxi-out time (off-block to take-off, in seconds) of departures at ten European airports. The score is RMSE. This folder holds the final solution, the history of every submitted version and what is needed to rebuild the final file. Licence: GNU GPL v3 (`LICENSE`).

## Layout

| folder | content |
|---|---|
| `final_submission/` | `main_final.py` rebuilds the final file from the stored components; walkthrough of the stages |
| `experiments/` | one folder per submitted version (`v01` to `v50`) with `main_vXX.py` and a short README; sources of earlier generations in `_code/` |
| `data/` | sources and links, downloader, copies of the derived inputs |
| `weights/` | trained models and the stored outputs of the Kaggle runs |
| `kaggle_evidence/` | notebooks and run status of every Kaggle job used |
| `reference/` | the submitted file of each version and the final file (`reference/results/`: the official score receipt of each upload) |
| `results/` | `versions.csv`, `score_trajectory.png` |
| `code/` | pipeline source, identical to the GitHub repository |

## Approach

A departure's taxi-out time is predicted as `p * (schedule gap) + (1 - p) * n`, where `p` is the probability that the recorded off-block time is a copy of the schedule (a label defect, common at Rome) and `n` is the taxi-out time of an ordinary departure. Both come from CatBoost models on 227 label-free features: NM flight-plan times, airport traffic and runway queues, METAR weather, aircraft rotation, adsb.lol ground tracks, OPDI ground events and same-stand arrival context. Kumo and AutoGluon heads and a CNN on each aircraft's own ADS-B sequence refine `n`.

A post-processing chain then uses facts visible in the data and in EUROCONTROL's published aggregates: the NM join window around the flight-plan time, a daily reconciliation against EUROCONTROL's daily pre-departure delay, a LightGBM corrector of the remaining error, evidence steps from ADS-B stand departures, a precision rule at Paris CDG, a level check at London Heathrow and, for January and July, an average of two runs of the chain (one per data release, with the organisers' per-release time shift added back). Every model is fitted on the twelve labelled months of 2025. A last step (B15) runs the chain with stronger learned corrections, a setting chosen with the public scores of our uploads and 2025 out-of-fold checks, and applies half of that change to every month outside Rome. The public-board uploads v47-v50 were leaderboard-weighted blends of our earlier uploads (B14); they are documented but are not part of the final file. Details and caveats: `code/final_2026_10_10/README.md`.

## Results

![RMSE by version](results/score_trajectory.png)

RMSE in seconds on January and July 2026 for each submitted version; the table with the change made in each version is `results/versions.csv`. The final file is the v46 configuration (223.5453) plus step 11 (B15) on every month. v47-v50 were public-board experiments with leaderboard-weighted blends (step 10); they are not used in the final file, which the organisers rank on February and June and compare with January and July.

## Final submission walkthrough

1. Evidence per departure is computed from the open sources: ADS-B tracks near the airports (adsb.lol), OPDI ground events, METAR, runway and stand context, NM flight times.
2. Base models (CatBoost, four seeds, trained on Kaggle GPUs) give the copy probability `p` and the ordinary taxi-out time `n`; a gated Rome head refines `p`.
3. Kumo and AutoGluon heads, a neighbour-aggregate stacker and the raw-trajectory head adjust `n`.
4. Rule steps apply the NM LOBT window, Rome's date-shift and copy tails, the monthly airport level and caps.
5. The daily reconciliation solves, per airport and day, EUROCONTROL's pre-departure delay equation and moves the long-delay departures.
6. A meta-corrector trained on the month-out 2025 output of the chain corrects the remaining error; Rome's day equations are solved again with the corrected departures.
7. Evidence steps use the recovered NM window of unmatched flights and the observed ADS-B stand departure.
8. A precision rule at LFPG and a level re-assertion at EGLL follow.
9. January and July were published twice (public and final ranking files) with a fresh +-6 s shift of the movement and block times; every label is computed from its own release's times (label = true taxi + 2 s). The chain is run on both releases and the two runs are averaged, plus the movement-time difference between the releases (`release_blend.py`, step B13).
10. B14, public-board experiments only (uploads v47-v50, not in the final file): a blend of earlier uploads whose weights are the bounded least-squares optimum of the exact public error products (for two scored files the mean product of their errors follows from their public scores and their difference). The weights are fitted on the public leaderboard, so this step is kept out of the final file.
11. B15, every month outside LIRF: half of the change from running the chain with stronger learned corrections (Kumo heads 0.6, stacker 0.75, meta-corrector 1.4 / 0.84), the direction that the public scores of the version history and of v48 -> v49 favour.

`final_submission/main_final.py` runs steps 3 to 11 from the stored components and checks the result against the reference file; `final_submission/README.md` lists every stage.

## Reproducing

```bash
pip install -r requirements.txt
python final_submission/main_final.py          # rebuild and compare with reference/peaceful-bridge_final.parquet
python experiments/v46/main_v46.py             # check a stored version
```

The first stages (features, base models, heads, trajectory models) need competition data, adsb.lol extracts and Kaggle GPUs; their outputs are stored in `data/` and `weights/` and the notebooks that produced them are in `kaggle_evidence/`. Sources and links are in `data/README.md`.

The large stored files (`data/`, `weights/`, `work/` and the `.parquet` files in `reference/`, about 10 GB) are kept out of the git repository by `.gitignore`; the code, documentation and score receipts are complete in git, and the stored files can be shared on request.

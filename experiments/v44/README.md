# v44

take-off-time precision rule at LFPG

- RMSE on January + July 2026: 223.8218
- submitted file: `reference/peaceful-bridge_v44.parquet`
- code: `code/final_2026_10_10/post/mvt_grid_rule.py`, `code/final_2026_10_10/README.md`
- training evidence: `kaggle_evidence/sorcererbi/prc-2026-final-train-f`, `-train-f2`, `-kumo-*`, `kaggle_evidence/kaggle-account-b/prc-2026-final-ag`, `kaggle_evidence/*/prc-adsb-extract-2026*`
- run: `python main_v44.py` checks the stored file; `python main_v44.py --rebuild` rebuilds it from the previous version's file
- reproducibility: rebuild verified: applying step B11 to the stored v43 file gives an identical file (sha256 match)

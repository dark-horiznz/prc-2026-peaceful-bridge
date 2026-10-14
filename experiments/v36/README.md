# v36

daily layer settings for non-Rome airports

- RMSE on January + July 2026: 228.0445
- submitted file: `reference/peaceful-bridge_v36.parquet`
- code: `code/final_2026_10_10/post/daily_layer.py`, `code/final_2026_10_10/README.md`
- training evidence: `kaggle_evidence/sorcererbi/prc-2026-final-train-f`, `-train-f2`, `-kumo-*`, `kaggle_evidence/kaggle-account-b/prc-2026-final-ag`, `kaggle_evidence/*/prc-adsb-extract-2026*`
- run: `python main_v36.py` checks the stored file
- reproducibility: stored file check only; produced by the final pipeline in code/final_2026_10_10 (not re-run on its own)

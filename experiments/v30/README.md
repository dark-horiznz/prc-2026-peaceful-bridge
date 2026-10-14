# v30

raw-trajectory CNN and LightGBM head

- RMSE on January + July 2026: 234.5124
- submitted file: `reference/peaceful-bridge_v30.parquet`
- code: `code/final_2026_10_10/build_v30.sh`, `code/final_2026_10_10/README.md`
- training evidence: `kaggle_evidence/sorcererbi/prc-2026-final-train-f`, `-train-f2`, `-kumo-*`, `kaggle_evidence/kaggle-account-b/prc-2026-final-ag`, `kaggle_evidence/*/prc-adsb-extract-2026*`
- run: `python main_v30.py` checks the stored file
- reproducibility: stored file check only; produced by the final pipeline in code/final_2026_10_10 (not re-run on its own)

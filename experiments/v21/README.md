# v21

three-system blend with Rome head

- RMSE on January + July 2026: 242.3340
- submitted file: `reference/peaceful-bridge_v21.parquet`
- code: `experiments/_code/v15_v22_adsb_corrector/research_leaps_2026_10_04`, `experiments/_code/v15_v22_adsb_corrector/research_gap_2026_10_04`
- training evidence: `kaggle_evidence/*/prc-adsb-extract-*` and `kaggle_evidence/kaggle-account-b/prc-adsb-refetch-2025` (ADS-B extraction)
- run: `python main_v21.py` checks the stored file
- reproducibility: stored file check only; sources in experiments/_code, Kaggle runs in kaggle_evidence/ (not re-run)

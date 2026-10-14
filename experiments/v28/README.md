# v28

neighbour-aggregate stacker

- RMSE on January + July 2026: 235.2385
- submitted file: `reference/peaceful-bridge_v28.parquet`
- code: `experiments/_code/v23_v28_blends/research_jump_2026_10_05`, `experiments/_code/v23_v28_blends/research_automl_2026_10_07`
- training evidence: `kaggle_evidence/kaggle-account-b/prc-2026-automl-ag-*` (AutoGluon), Kumo runs `prc-2026-kumo3-*`, `prc-2026-taxi-out-v26*`
- run: `python main_v28.py` checks the stored file
- reproducibility: stored file check only; sources in experiments/_code, Kaggle runs in kaggle_evidence/ (not re-run)

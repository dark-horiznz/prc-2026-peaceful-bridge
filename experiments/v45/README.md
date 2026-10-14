# v45

level re-assertion at EGLL (final configuration)

- RMSE on January + July 2026: 223.7774
- submitted file: `reference/peaceful-bridge_v45.parquet`
- code: `code/final_2026_10_10/post/level_final.py`, `code/final_2026_10_10/README.md`
- training evidence: `kaggle_evidence/sorcererbi/prc-2026-final-train-f`, `-train-f2`, `-kumo-*`, `kaggle_evidence/kaggle-account-b/prc-2026-final-ag`, `kaggle_evidence/*/prc-adsb-extract-2026*`
- run: `python main_v45.py` checks the stored file; `python main_v45.py --rebuild` rebuilds it from the previous version's file
- reproducibility: rebuild verified: applying step B12 to the stored v44 file gives an identical file (sha256 match)

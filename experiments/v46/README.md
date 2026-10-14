# v46

release blend: the public-release run (v45) averaged with the run of the same chain on the final release, plus the take-off-time shift between the releases (model-only configuration; the final file adds step B15)

- RMSE on January + July 2026: 223.5453
- submitted file: `reference/peaceful-bridge_v46.parquet`
- code: `code/final_2026_10_10/post/release_blend.py`, `code/final_2026_10_10/README.md` (section "Release blend")
- inputs: `reference/peaceful-bridge_v45.parquet` (public run), `reference/peaceful-bridge_final_b12.parquet` (final file before step B13), both ranking releases
- run: `python main_v46.py` checks the stored file; `python main_v46.py --rebuild` rebuilds it from the two runs

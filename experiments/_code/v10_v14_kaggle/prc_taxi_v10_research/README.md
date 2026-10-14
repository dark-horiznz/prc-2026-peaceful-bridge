# PRC 2026 taxi-out: research pass of 1 Oct 2026 (v10 prototype)

Setup: unzip `prc-2026-datasets.zip` into `$PRC_ROOT/data` and create `$PRC_ROOT/work`
(default `PRC_ROOT` = `../prc2026_work` relative to this folder). Needs `lightgbm` in the venv.

    export PRC_ROOT=".../prc2026_work"
    ../.venv/bin/python feats.py      # ~30 s, builds work/feats.parquet (train + ranking departures)
    ../.venv/bin/python final.py      # ~25 min on 10 CPU cores, writes work/peaceful-bridge_v10_candidate.parquet
    ../.venv/bin/python census.py     # risk census of the ranking rows (needs oof_full_*.parquet from experiments/run3.py)

Experiment scripts in `experiments/` were run from the work directory (they import load/feats/exp).
`outputs/` holds the candidate parquet built on 1 Oct 2026, its per-row components, stats JSON and notes.
The candidate is NOT submitted.

## Notebooks (built 1 Oct 2026)
- `../PRC_2026_Taxi_Out_v10_Colab.ipynb` — Colab GPU: CatBoost + XGBoost (+ LightGBM) inside the v10 structure; writes peaceful-bridge_v10.parquet. Generator: `build_colab_v10.py`; local CPU smoke runner: `smoke_v10.py`.
- `../PRC_2026_Kumo_Tabular_Kaggle.ipynb` — Kaggle GPU: NVIDIA Kumo Tabular as an extra normal-taxi model, blended with the v10 outputs; writes peaceful-bridge_v11.parquet if it helps by >= 0.5%. Generator: `build_kaggle_kumo.py`; smoke runner: `smoke_kumo.py` (needs a venv with torch + `pip install git+https://github.com/NVIDIA/structured-data-models.git`; the PyPI package is an empty placeholder).
- `../PRC_2026_Taxi_Out_v10_Kaggle_fast.ipynb` — lighter, checkpointed v10 for Kaggle (the full one needs > 12 h there). Generator: `build_kaggle_fast.py`; smoke runner: `smoke_fast.py`.
- `../PRC_2026_Taxi_Out_v11_Kaggle.ipynb` — v10 structure + public METAR weather (`weather.py`) + rotation matching (`rotation.py`), slower settings, 2 seeds. Built by `python build_kaggle_fast.py v11` (plain `fast` builds the v10 fast notebook). Needs the private datasets prc-2026-datasets and prc-metar-2025-2026 (weather CSVs from `weather.fetch`).
- Experiments of 2 Oct: `experiments/wx_test.py` (weather), `experiments/wx_capacity.py` (data size / capacity), `experiments/rot_test.py` (rotation matching).
- 3-4 Oct: `outputs/kaggle_v11/` = weather+rotation Kaggle run (submitted as v12, 278.104); `outputs/kumo_blend/` = Kumo predictions (holdout + test) and the fast-run blend (submitted as v11, 281.074); `outputs/blend_v13/peaceful-bridge_v13.parquet` = v12 model blended with Kumo at weight 0.3 (search in `outputs/blend_v13_search.json`).

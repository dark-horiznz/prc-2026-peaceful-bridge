# Kaggle evidence

Notebook source (`*.ipynb`), `kernel-metadata.json` and run status of every Kaggle job used by the pipeline, pulled read-only from the three accounts that ran them. Their outputs are the files in `../weights/predictions/` and the model files in `../weights/models/`. Status is the Kaggle worker status at the time of the pull. `kaggle-account-b` and `kaggle-account-c` are placeholders for the second and third account; to rerun a job, replace them with your own Kaggle username.

| account | notebook | device | status | purpose | input datasets |
|---|---|---|---|---|---|
| kaggle-account-b | [prc-2026-automl-ag-f](kaggle-account-b/prc-2026-automl-ag-f) | CPU | COMPLETE | AutoGluon / LightAutoML runs | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| kaggle-account-b | [prc-2026-automl-ag-h](kaggle-account-b/prc-2026-automl-ag-h) | CPU | COMPLETE | AutoGluon / LightAutoML runs | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| kaggle-account-b | [prc-2026-final-ag](kaggle-account-b/prc-2026-final-ag) | CPU | COMPLETE | AutoGluon LightGBM-XT head | prc-2026-final-data, prc-adsb-features-final, prc-context-features-final, prc-metar-2025-2026, prc-opdi-features-final |
| kaggle-account-b | [prc-2026-final-kumo-rb](kaggle-account-b/prc-2026-final-kumo-rb) | GPU | COMPLETE | Kumo tabular foundation-model head | prc-2026-final-data, prc-adsb-features-final, prc-context-features-final, prc-metar-2025-2026, prc-opdi-features-final |
| kaggle-account-b | [prc-2026-kumo3-a](kaggle-account-b/prc-2026-kumo3-a) | GPU | COMPLETE | Kumo runs of earlier generations | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| kaggle-account-b | [prc-2026-kumo3-b](kaggle-account-b/prc-2026-kumo3-b) | GPU | COMPLETE | Kumo runs of earlier generations | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| kaggle-account-b | [prc-2026-taxi-out-v23a](kaggle-account-b/prc-2026-taxi-out-v23a) | GPU | COMPLETE | 12-month out-of-fold base models | prc-2026-datasets, prc-adsb-features-v2, prc-metar-2025-2026, prc-opdi-features |
| kaggle-account-b | [prc-2026-taxi-out-v23b](kaggle-account-b/prc-2026-taxi-out-v23b) | GPU | COMPLETE | 12-month out-of-fold base models | prc-2026-datasets, prc-adsb-features-v2, prc-metar-2025-2026, prc-opdi-features |
| kaggle-account-b | [prc-2026-taxi-out-v26a](kaggle-account-b/prc-2026-taxi-out-v26a) | GPU | COMPLETE | 12-month out-of-fold base models | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| kaggle-account-b | [prc-2026-taxi-out-v26b](kaggle-account-b/prc-2026-taxi-out-v26b) | GPU | COMPLETE | 12-month out-of-fold base models | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| kaggle-account-b | [prc-adsb-extract-2025](kaggle-account-b/prc-adsb-extract-2025) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| kaggle-account-b | [prc-adsb-extract-2026](kaggle-account-b/prc-adsb-extract-2026) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| kaggle-account-b | [prc-adsb-extract-2026fj1](kaggle-account-b/prc-adsb-extract-2026fj1) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| kaggle-account-b | [prc-adsb-extract-2026fj2](kaggle-account-b/prc-adsb-extract-2026fj2) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| kaggle-account-b | [prc-adsb-extract-2026fj3](kaggle-account-b/prc-adsb-extract-2026fj3) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| kaggle-account-b | [prc-adsb-extract-2026fj4](kaggle-account-b/prc-adsb-extract-2026fj4) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| kaggle-account-b | [prc-adsb-extract-2026fj5](kaggle-account-b/prc-adsb-extract-2026fj5) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| kaggle-account-b | [prc-adsb-extract-2026fj6](kaggle-account-b/prc-adsb-extract-2026fj6) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| kaggle-account-b | [prc-adsb-extract-2026fj7](kaggle-account-b/prc-adsb-extract-2026fj7) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| kaggle-account-b | [prc-adsb-refetch-2025](kaggle-account-b/prc-adsb-refetch-2025) | CPU | COMPLETE | adsb.lol re-fetch of missing days |  |
| sorcererbi | [prc-2026-final-kumo-c](sorcererbi/prc-2026-final-kumo-c) | GPU | COMPLETE | Kumo tabular foundation-model head | prc-2026-final-data, prc-adsb-features-final, prc-context-features-final, prc-metar-2025-2026, prc-opdi-features-final |
| sorcererbi | [prc-2026-final-kumo-da](sorcererbi/prc-2026-final-kumo-da) | GPU | COMPLETE | Kumo tabular foundation-model head | prc-2026-final-data, prc-adsb-features-final, prc-context-features-final, prc-metar-2025-2026, prc-opdi-features-final |
| sorcererbi | [prc-2026-final-kumo-db](sorcererbi/prc-2026-final-kumo-db) | GPU | COMPLETE | Kumo tabular foundation-model head | prc-2026-final-data, prc-adsb-features-final, prc-context-features-final, prc-metar-2025-2026, prc-opdi-features-final |
| sorcererbi | [prc-2026-final-kumo-ra](sorcererbi/prc-2026-final-kumo-ra) | GPU | COMPLETE | Kumo tabular foundation-model head | prc-2026-final-data, prc-adsb-features-final, prc-context-features-final, prc-metar-2025-2026, prc-opdi-features-final |
| sorcererbi | [prc-2026-final-train-e](sorcererbi/prc-2026-final-train-e) | GPU | COMPLETE | base system E (not used in the final file) | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-2026-final-train-f](sorcererbi/prc-2026-final-train-f) | GPU | COMPLETE | base CatBoost F, seeds 0 and 1 | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-2026-final-train-f2](sorcererbi/prc-2026-final-train-f2) | GPU | COMPLETE | base CatBoost F, seeds 2 and 3 | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-2026-kumo-tabular](sorcererbi/prc-2026-kumo-tabular) | GPU | COMPLETE | Kumo runs of earlier generations | prc-2026-datasets, prc-v10-fast-outputs |
| sorcererbi | [prc-2026-kumo3-c](sorcererbi/prc-2026-kumo3-c) | GPU | COMPLETE | Kumo runs of earlier generations | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-2026-kumo3-ra](sorcererbi/prc-2026-kumo3-ra) | GPU | COMPLETE | Kumo runs of earlier generations | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-2026-kumo3-rb](sorcererbi/prc-2026-kumo3-rb) | GPU | COMPLETE | Kumo runs of earlier generations | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-2026-taxi-out-v10-fast](sorcererbi/prc-2026-taxi-out-v10-fast) | GPU | COMPLETE | early base-model runs | prc-2026-datasets |
| sorcererbi | [prc-2026-taxi-out-v11](sorcererbi/prc-2026-taxi-out-v11) | GPU | COMPLETE | early base-model runs | prc-2026-datasets, prc-metar-2025-2026 |
| sorcererbi | [prc-2026-taxi-out-v24b](sorcererbi/prc-2026-taxi-out-v24b) | GPU | COMPLETE | 12-month out-of-fold base models | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-2026-taxi-out-v26c](sorcererbi/prc-2026-taxi-out-v26c) | GPU | COMPLETE | 12-month out-of-fold base models | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-2026-taxi-out-v26f](sorcererbi/prc-2026-taxi-out-v26f) | GPU | COMPLETE | 12-month out-of-fold base models | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-2026-valid-ag-fj](sorcererbi/prc-2026-valid-ag-fj) | CPU | COMPLETE | head check on February and June 2025 | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-2026-valid-kumo-fj](sorcererbi/prc-2026-valid-kumo-fj) | GPU | COMPLETE | head check on February and June 2025 | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| sorcererbi | [prc-adsb-extract-2025](sorcererbi/prc-adsb-extract-2025) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| sorcererbi | [prc-adsb-extract-2025b1](sorcererbi/prc-adsb-extract-2025b1) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| sorcererbi | [prc-adsb-extract-2025b2](sorcererbi/prc-adsb-extract-2025b2) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| sorcererbi | [prc-adsb-extract-2025b3](sorcererbi/prc-adsb-extract-2025b3) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| sorcererbi | [prc-adsb-extract-2025b4](sorcererbi/prc-adsb-extract-2025b4) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| sorcererbi | [prc-adsb-extract-2025b5](sorcererbi/prc-adsb-extract-2025b5) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| sorcererbi | [prc-adsb-extract-2026](sorcererbi/prc-adsb-extract-2026) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| sorcererbi | [prc-adsb-extract-pilot](sorcererbi/prc-adsb-extract-pilot) | CPU | COMPLETE | adsb.lol ground-track extraction |  |
| kaggle-account-c | [prc-2026-kumo2-a](kaggle-account-c/prc-2026-kumo2-a) | GPU | COMPLETE | Kumo runs of earlier generations | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| kaggle-account-c | [prc-2026-kumo2-b](kaggle-account-c/prc-2026-kumo2-b) | GPU | COMPLETE | Kumo runs of earlier generations | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |
| kaggle-account-c | [prc-2026-taxi-out-v24a](kaggle-account-c/prc-2026-taxi-out-v24a) | GPU | COMPLETE | 12-month out-of-fold base models | prc-2026-datasets, prc-adsb-features-v2, prc-context-features, prc-metar-2025-2026, prc-opdi-features |

The input datasets named in the table are private Kaggle datasets of the same accounts (competition files, ADS-B / OPDI / context feature tables, METAR); the corresponding tables are in `../data/` (`competition/`, `derived/`), so the notebooks can be re-run on new private datasets built from them. `pull.log` lists the pull; `../tools/pull_kaggle_evidence.sh` repeats it. The full v10 notebook (`sorcererbi/prc-2026-taxi-out-v10`) was cancelled before it wrote a file and is not included.

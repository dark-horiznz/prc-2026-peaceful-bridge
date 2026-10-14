# Data

Everything the pipeline reads, where it comes from, and where it sits in this folder.

| Folder | Content | Source / licence |
|---|---|---|
| `competition/` | `ranking.parquet`, `submitting.parquet`, `final_ranking.parquet`, `final_submitting.parquet` (copied, the files the final chain reads). The 12 `training_2025-*.parquet` months are only needed by the upstream stages and are not copied; their labelled rows are inside `derived/movements.parquet` | PRC Data Challenge 2026, https://ansperformance.eu/study/data-challenge/dc2026/data.html. Participants download them from the OpenSky MinIO bucket `prc-2026-datasets` (https://s3-console.opensky-network.org, SSO login). Challenge terms: not redistributable, so they are not in the GitHub repository |
| `external/eurocontrol/` | `all_pre_departure_delays_{2025,2026}.csv`, `taxi_out_additional_time_{2025,2026}.csv` | EUROCONTROL performance data, https://www.eurocontrol.int/performance/data/download/csv/ and https://ansperformance.eu/data/ (use confirmed open for the challenge by the organisers). `python download_public_data.py` fetches them |
| `external/metar/` | hourly METAR of the ten airports | Iowa Environmental Mesonet ASOS archive, https://mesonet.agron.iastate.edu/request/download.phtml (open) |
| adsb.lol (not copied) | daily `globe_history` readsb archives, ground tracks near the ten airports | https://github.com/adsblol/globe_history_2025 and `globe_history_2026` (ODbL 1.0, "adsb.lol contributors"). Extracted on Kaggle: see `../kaggle_evidence/*/prc-adsb-extract-*` |
| OPDI (not copied) | flight events v0.0.2 | https://www.opdi.aero/ (EUROCONTROL / OpenSky Network, open data) |
| `derived/` | tables computed from the sources above: `movements.parquet` (all movements, one table), `evidence/` (ADS-B, OPDI and context features per departure), frozen 2025 validation frames and published-mean tables | produced by `code/final_2026_10_10/run_final_features.sh`; copies of the exact files used for the submitted file |

Not used because not open: OpenSky Trino and OpenSky state vectors (ruled out by the organisers).

`derived/` and `competition/` are listed in `.gitignore`; only `README.md` and the downloader are meant for version control.

# Analysis scripts (4 Oct 2026)

Scripts were run with the project virtualenv (`../../.venv/bin/python`) against the extracted competition data and caches:

- `<scratch>` (official parquet files), `<scratch>` (`all.parquet`, `feats.parquet`)
- v12/v13 saved predictions under `prc_taxi_v10_research/outputs/`

Paths inside the scripts point at the session scratch directory; adjust before re-running.

| Script | What it produces |
|---|---|
| `budget.py`, `penalty.py` | error budget by population/airport; assembly penalty by airport (Rome) |
| `lirf_stepA.py`, `lirf_hedge_loo.py`, `lirf_hedge_bands.py` | LIRF NM-missing glitch classes by delay band; leave-one-out and leave-one-month-out hedge evaluation |
| `bigD.py`, `monsters.py` | extreme-delay rows in training and the ranking exposure |
| `lirf_echo.py`, `lirf_detector.py` | arrival-echo link test (closed: no gain) |
| `proxy_trust.py` | NM `AOBT_3` default-value plateaus per airport |
| `lintree.py` | `linear_tree` vs standard LightGBM on ordinary rows |
| `adsb/parse_day.py`, `adsb/dl_day.sh` | stream one adsb.lol day (parallel range download, then parse) |
| `adsb/pilot_eval.py`, `adsb/blend_variants.py`, `adsb/pilot_regime.py`, `adsb/coverage_day.py` | ADS-B pilot: matching, accuracy, blends, coverage |

Data attribution: ADS-B traces from adsb.lol contributors (ODbL 1.0). Derived ADS-B tables are not committed.

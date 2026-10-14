# Experiments

One folder per submitted version. Each folder has `main_vXX.py` and a short README. `python main_vXX.py` checks the stored submission of that version; `--rebuild` rebuilds it where the stored components allow (see the reproducibility line of each README). Sources of the earlier generations are in `_code/`.

| version | RMSE | change |
|---|---:|---|
| [v1](v01/) | 539.1316 | LightGBM baseline on time-difference features (take-off minus NM times) |
| [v3](v03/) | 605.0844 | NM time-difference features removed; congestion and historical-average features |
| [v4](v04/) | 303.1095 | LightGBM, XGBoost and CatBoost ensemble with NM time differences and congestion features |
| [v5](v05/) | 297.5078 | direct CatBoost plus residual-on-NM-AOBT hybrid with seasonal models and traffic features |
| [v6](v06/) | 296.0464 | more trees; global and per-airport residual models blended 50/50 |
| [v7](v07/) | 295.8242 | harmful specialists removed; three final seeds |
| [v8](v08/) | 296.0774 | retrain of v7 (timestamp-mixture experiment rejected) |
| [v9](v09/) | 290.1149 | schedule-copy detector p and ordinary-taxi model n combined as p*gap+(1-p)*n |
| [v10](v10/) | 284.0674 | same method with XGBoost and CatBoost on a Kaggle GPU run |
| [v11](v11/) | 281.0736 | Kumo tabular foundation-model blend added |
| [v12](v12/) | 278.1040 | CatBoost with METAR weather and aircraft-rotation features |
| [v13](v13/) | 276.1954 | v12 plus Kumo blend at weight 0.3 |
| [v14](v14/) | 275.3333 | Rome (LIRF) copy hedge |
| [v15](v15/) | 261.0343 | adsb.lol ground-track corrector (own pushback evidence) |
| [v16](v16/) | 251.8047 | month-out corrector with ADS-B first-seen features |
| [v17](v17/) | 251.2023 | ADS-B and OPDI corrector refinement |
| [v18](v18/) | 246.2286 | NM LOBT join window, OPDI evidence, Rome arrival rule |
| [v19](v19/) | 244.5739 | ADS-B evidence inside the base model |
| [v20](v20/) | 243.7865 | per-row blend of v18 and the new-base system |
| [v21](v21/) | 242.3340 | three-system blend with Rome head |
| [v22](v22/) | 241.8713 | monthly airport level from EUROCONTROL published taxi-out means |
| [v23](v23/) | 241.6258 | Rome tail patch |
| [v24](v24/) | 239.3875 | 12-month out-of-fold models with runway and context features |
| [v25](v25/) | 238.5302 | five-system blend including the context-feature base |
| [v26](v26/) | 236.0475 | further systems and NM-gated Rome head |
| [v27](v27/) | 235.5926 | AutoGluon LightGBM-XT head |
| [v28](v28/) | 235.2385 | neighbour-aggregate stacker |
| [v29](v29/) | 235.1317 | final pipeline rebuilt end to end (GPU base, stacker, gated Rome head) |
| [v30](v30/) | 234.5124 | raw-trajectory CNN and LightGBM head |
| [v31](v31/) | 234.7178 | Kumo and AutoGluon long-prediction guard at every airport |
| [v32](v32/) | 228.9953 | daily reconciliation with EUROCONTROL pre-departure delays |
| [v33](v33/) | 228.1190 | Rome-only guard, four seeds, all-row trajectory model, caps |
| [v34](v34/) | 230.8221 | daily-layer variants with day-shift bet |
| [v35](v35/) | 228.4730 | daily layer with IFR filter, count correction, off-block day key |
| [v36](v36/) | 228.0445 | daily layer settings for non-Rome airports |
| [v37](v37/) | 227.2836 | meta-corrector |
| [v38](v38/) | 227.1381 | meta-corrector trained on trajectory-patched out-of-fold output |
| [v39](v39/) | 226.6189 | long-row stage in the meta-corrector |
| [v40](v40/) | 224.8586 | day diagnostics, trajectory candidate and ADS-B sequence summaries in the meta-corrector |
| [v41](v41/) | 224.2987 | meta weights 1.0/0.5, recovered-orphan window, stand-departure blend |
| [v42](v42/) | 224.2848 | Rome long-row re-solve |
| [v43](v43/) | 224.1097 | ADS-B stand evidence in the meta-corrector |
| [v44](v44/) | 223.8218 | take-off-time precision rule at LFPG |
| [v45](v45/) | 223.7774 | level re-assertion at EGLL (final configuration) |

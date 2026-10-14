"""Neighbour-aggregate LightGBM stacker (research_jump_2026_10_05/codex_setmodel 'aggregate_lgbm', fit_aggregate_full.py),
refitted on system F: residual target clip(y - F, +-1800) on 2025 out-of-fold rows; features = the departure's own label-free
movement fields + +-5/15/60 min aggregates of F's predictions over the airport / runway / stand queues (prepare.py).
Applied with alpha 0.5 to non-Rome departures whose prediction is <= 3000 s (as in v28).

usage: python stacker.py cv   <cache_dir>            -> cache_dir/cv_oof.parquet + month-pair-fold report
       python stacker.py full <cache_dir> <out.parquet> -> corrections for the ranking rows (MVT_ID, corr)"""
import json, sys
import numpy as np, pandas as pd, lightgbm as lgb
from pathlib import Path
mode, cache = sys.argv[1], Path(sys.argv[2])
info = json.loads((cache / "info.json").read_text()); meta = pd.read_parquet(cache / "meta.parquet"); n = info["n_train"]
X = np.load(cache / "X.npy", mmap_mode="r")
y = np.clip(meta.y.to_numpy()[:n] - meta.E.to_numpy()[:n], -1800, 1800)
cats = info["categorical_indices"]; names = info["feature_names"][:X.shape[1]]
P = dict(n_estimators=400, learning_rate=.04, num_leaves=31, min_child_samples=250, max_bin=63, reg_lambda=30, reg_alpha=1,
         colsample_bytree=.9, subsample=.85, subsample_freq=1, n_jobs=6, verbosity=-1, random_state=20261006, deterministic=True,
         force_col_wise=True)
ALPHA = 0.5
def apply(pred, corr, apt):
    out = pred.copy(); mv = (apt != "LIRF") & (pred <= 3000) & np.isfinite(corr)
    out[mv] = np.maximum(pred[mv] + ALPHA * corr[mv], 0); return out
if mode == "cv":
    folds = meta.fold.to_numpy()[:n]; corr = np.full(n, np.nan)
    for f in sorted(set(folds)):
        tr = folds != f
        m = lgb.LGBMRegressor(**P).fit(X[:n][tr], y[tr], categorical_feature=cats, feature_name=names)
        corr[~tr] = np.clip(m.predict(X[:n][~tr]), -1800, 1800); print("fold", f, flush=True)
    pred = meta.E.to_numpy()[:n]; yy = meta.y.to_numpy()[:n]; apt = meta.apt.to_numpy()[:n]
    new = apply(pred, corr, apt); jj = np.isin(meta.mo.to_numpy()[:n], [1, 7])
    rm = lambda p, k: np.sqrt(np.mean((p[k] - yy[k]) ** 2))
    rep = {"all": [rm(pred, slice(None)), rm(new, slice(None))], "JanJul": [rm(pred, jj), rm(new, jj)],
           "FebJun": [rm(pred, np.isin(meta.mo.to_numpy()[:n], [2, 6])), rm(new, np.isin(meta.mo.to_numpy()[:n], [2, 6]))],
           "per_fold_MSE_gain_pct": {f: float(100 * (1 - np.sum((new[folds == f] - yy[folds == f]) ** 2) / np.sum((pred[folds == f] - yy[folds == f]) ** 2))) for f in sorted(set(folds))}}
    print(json.dumps(rep, indent=1))
    pd.DataFrame({"MVT_ID": meta.MVT_ID.to_numpy()[:n], "corr": corr}).to_parquet(cache / "cv_oof.parquet", index=False)
    json.dump(rep, open(cache / "cv_report.json", "w"), indent=1)
else:
    m = lgb.LGBMRegressor(**P).fit(X[:n], y, categorical_feature=cats, feature_name=names)
    corr = np.clip(m.predict(X[n:]), -1800, 1800)
    pd.DataFrame({"MVT_ID": meta.MVT_ID.to_numpy()[n:], "corr": corr}).to_parquet(sys.argv[3], index=False)
    m.booster_.save_model(str(cache / "stacker_full.txt"))
    print("rank corrections", pd.Series(corr).describe().round(1).to_dict())

"""Full fit of the neighbour-aggregate LightGBM stacker (same settings as train_lgbm.py) on all 2025 rows, predicting the
2026 ranking rows.  Writes results/aggregate_lgbm_rank.parquet (MVT_ID, corr).  Correction is relative to system E."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '6')
from pathlib import Path
import json, numpy as np, pandas as pd, lightgbm as lgb
ROOT = Path(__file__).resolve().parent
info = json.loads((ROOT / 'cache/info.json').read_text())
meta = pd.read_parquet(ROOT / 'cache/meta.parquet'); n = info['n_train']
X = np.load(ROOT / 'cache/X.npy', mmap_mode='r')
y = np.clip(meta.y.to_numpy()[:n] - meta.E.to_numpy()[:n], -1800, 1800)
cats = info['categorical_indices']; names = info['feature_names'][:X.shape[1]]
m = lgb.LGBMRegressor(n_estimators=400, learning_rate=.04, num_leaves=31, min_child_samples=250, max_bin=63, reg_lambda=30, reg_alpha=1,
                      colsample_bytree=.9, subsample=.85, subsample_freq=1, n_jobs=6, verbosity=-1, random_state=20261006, deterministic=True,
                      force_col_wise=True)
m.fit(X[:n], y, categorical_feature=cats, feature_name=names)
corr = np.clip(m.predict(X[n:]), -1800, 1800)
out = pd.DataFrame({'MVT_ID': meta.MVT_ID.to_numpy()[n:], 'corr': corr})
assert len(out) == 344841 and out.MVT_ID.is_unique
out.to_parquet(ROOT / 'results/aggregate_lgbm_rank.parquet', index=False)
m.booster_.save_model(str(ROOT / 'models/aggregate_lgbm_full.txt'))
print('rank corrections', out['corr'].describe().round(1).to_dict())

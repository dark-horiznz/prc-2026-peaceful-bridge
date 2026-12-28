"""Fully nested base estimates: classifier weight p and operational estimate n for month pair j from models that saw neither j nor
the outer pair k (fixed settings of ablation_models.py). Fifteen unordered pairs, two models each; both held-out pairs are scored.
usage: python nested_base.py <train_X.parquet> <F_val_prestack.parquet> <out dir> <shard> <shards> <threads>"""
import json, os, sys, time, itertools
import numpy as np, pandas as pd, lightgbm as lgb
Xp, Fp, out, sh, ns, nt = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
os.makedirs(out, exist_ok=True); meta = json.load(open(Xp + ".json")); FE = meta["feats"]
X = pd.read_parquet(Xp); fold = pd.read_parquet(Fp, columns=["MVT_ID", "fold"]).set_index("MVT_ID").fold.reindex(X.MVT_ID).to_numpy()
for c in meta["cats"]: X[c] = X[c].astype("category")
y = X.y.to_numpy(float); d = X.g_SCHED.to_numpy(float); ids = X.MVT_ID.to_numpy()
cp = np.abs(y - d) <= 10; om = ~cp & (y >= 0) & (y <= 7200)
P = dict(learning_rate=0.12, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
         max_bin=127, num_threads=nt, verbosity=-1, seed=7)
for i, (a, b) in enumerate(itertools.combinations(sorted(set(fold)), 2)):
    f = f"{out}/pair_{a}_{b}.parquet"
    if i % ns != sh or os.path.exists(f): continue
    t = time.time(); tr = (fold != a) & (fold != b); te = ~tr
    m = lgb.train(dict(P, objective="regression"), lgb.Dataset(X.loc[tr & om, FE], y[tr & om]), 300); n = np.maximum(m.predict(X.loc[te, FE]), 0)
    m = lgb.train(dict(P, objective="binary"), lgb.Dataset(X.loc[tr, FE], cp[tr].astype(float)), 300); p = m.predict(X.loc[te, FE])
    pd.DataFrame({"MVT_ID": ids[te], "fold": fold[te], "p": p.astype("float32"), "n": n.astype("float32")}).to_parquet(f, index=False)
    print(a, b, f"{time.time()-t:.0f}s", flush=True)
print("done", flush=True)

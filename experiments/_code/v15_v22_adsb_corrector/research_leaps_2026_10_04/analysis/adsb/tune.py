"""Corrector hyperparameters, day-grouped CV, FEATS_STP, shrink 1.0."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP as FEATS, PARAMS, prep_validation
D, E, elig = prep_validation(sys.argv[1])
y = D.y.to_numpy(); p0 = D.pred.to_numpy(); base = ((p0 - y) ** 2).sum(); N = len(D)
grid = {
    "current (600, lr .03, 31 leaves)": {},
    "1500 trees, lr .02, 63 leaves, mcs 200": dict(n_estimators=1500, learning_rate=0.02, num_leaves=63, min_child_samples=200),
    "1000 trees, lr .03, 15 leaves": dict(n_estimators=1000, learning_rate=0.03, num_leaves=15),
    "1200 trees, lr .03, 31 leaves, clip 2400": dict(n_estimators=1200),
}
for name, upd in grid.items():
    prm = dict(PARAMS, **upd); clip = 2400.0 if "clip 2400" in name else c.CLIP
    oof = np.zeros(len(E))
    for tr, te in GroupKFold(10).split(E, groups=E.day):
        oof[te] = lgb.LGBMRegressor(**prm).fit(E.iloc[tr][FEATS], E.r.iloc[tr].clip(-clip, clip)).predict(E.iloc[te][FEATS])
    for s in (0.95, 1.0):
        new = p0.copy(); new[elig] = np.maximum(E.pred + s * oof, 0)
        print(f"{name:42s} s={s}: all {np.sqrt(((new - y) ** 2).sum() / N):.2f}", flush=True)

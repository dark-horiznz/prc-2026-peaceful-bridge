"""Cheap corrector refinements on the v17 config: LIRF copy-mixture hints, 3-seed bagging (day-grouped CV)."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, prep_validation
from v17_lib import BIG
D, E, elig = prep_validation(sys.argv[1])
y = D.y.to_numpy(); p0 = D.pred.to_numpy(); N = len(D)
ok = ~E.apt.astype(str).isin(["LFPG", "LTFM"]).to_numpy()
for col, ev in [("mix_left", "taxi_left_st"), ("mix_first", "taxi_first"), ("mix_left_old", "taxi_left")]:
    E[col] = E.p * E.g_SCHED + (1 - E.p) * E[ev] - E.pred
HINT = ["mix_left", "mix_first", "mix_left_old"]
def run(feats, seeds=(0,)):
    oof = np.zeros(len(E))
    for sd in seeds:
        for tr, te in GroupKFold(10).split(E, groups=E.day):
            oof[te] += lgb.LGBMRegressor(**dict(BIG, random_state=sd)).fit(E.iloc[tr][feats], E.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(E.iloc[te][feats]) / len(seeds)
    new = p0.copy(); idx = np.flatnonzero(elig)[ok]; new[idx] = np.maximum(E.pred.to_numpy()[ok] + oof[ok], 0)
    return np.sqrt(((new - y) ** 2).mean()), oof
for name, feats, seeds in [("v17 config (1 seed)", FEATS_STP, (0,)), ("+ LIRF mixture hints", FEATS_STP + HINT, (0,)),
                           ("v17 config, 3 seeds", FEATS_STP, (0, 1, 2)), ("+ hints, 3 seeds", FEATS_STP + HINT, (0, 1, 2))]:
    r, oof = run(feats, seeds)
    print(f"{name:26s} all {r:.2f}", flush=True)

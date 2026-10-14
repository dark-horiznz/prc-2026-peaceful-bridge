"""Learning curve of the stand-aware corrector: train on a fraction of the training days in each fold."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_ST as FEATS, PARAMS, prep_validation
D, E, elig = prep_validation(sys.argv[1])
y = D.y.to_numpy(); p0 = D.pred.to_numpy(); e0 = (p0 - y) ** 2
rng = np.random.default_rng(0)
for frac in [0.25, 0.5, 0.75, 1.0]:
    oof = np.zeros(len(E))
    for tr, te in GroupKFold(10).split(E, groups=E.day):
        days = E.day.iloc[tr].unique()
        keep = set(rng.choice(days, max(1, int(round(frac * len(days)))), replace=False))
        tr = tr[E.day.iloc[tr].isin(keep).to_numpy()]
        oof[te] = lgb.LGBMRegressor(**PARAMS).fit(E.iloc[tr][FEATS], E.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(E.iloc[te][FEATS])
    new = p0.copy(); new[elig] = np.maximum(E.pred + 0.95 * oof, 0); e = (new - y) ** 2
    print(f"train-day fraction {frac:.2f} (~{int(frac * 56)} days): all {np.sqrt(e.mean()):.2f}  SSE {(e.sum() / e0.sum() - 1) * 100:+.2f}%", flush=True)

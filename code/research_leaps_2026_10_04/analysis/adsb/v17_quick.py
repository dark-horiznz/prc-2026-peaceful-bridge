"""Pass-1 big corrector with an ADS-B-only stage-1 estimate as an extra input (day-grouped CV)."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP
from v17_lib import BIG, load_validation
D, E, elig = load_validation(sys.argv[1], sys.argv[2])
y = D.y.to_numpy(); p0 = D.pred.to_numpy(); N = len(D); base = ((p0 - y) ** 2).sum()
oof = np.zeros(len(E))
for tr, te in GroupKFold(10).split(E, groups=E.day):
    oof[te] = lgb.LGBMRegressor(**BIG).fit(E.iloc[tr][FEATS_STP + ["d_s1"]], E.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(E.iloc[te][FEATS_STP + ["d_s1"]])
new = p0.copy(); new[elig] = np.maximum(E.pred + oof, 0)
e = (new - y) ** 2
print(f"pass-1 big + ADS-B-only stage-1, s=1.0: all {np.sqrt(e.mean()):.2f} | SSE {(e.sum() / base - 1) * 100:+.2f}%")

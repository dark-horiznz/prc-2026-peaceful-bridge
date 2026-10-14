"""v17 validation: pass-1 corrector with / without the stage-1 estimate, then the neighbour second pass.

usage: python v17_cv.py <features_425.parquet> <s1.parquet> <oof_out.parquet>
Day-grouped CV (10 folds) on Jan+Jul 2025, base = v13 validation rebuild (315.12).
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP
from v17_lib import BIG, FEATS1, NB, BASE2, load_validation, takeoff_ts, add_nb

D, E, elig = load_validation(sys.argv[1], sys.argv[2])
y = D.y.to_numpy(); p0 = D.pred.to_numpy(); N = len(D); base = ((p0 - y) ** 2).sum()
print(f"base {np.sqrt(base / N):.2f} | eligible {elig.sum():,} | eligible with s1 {E.s1.notna().sum():,}")


def cv(F, feats, target, prm):
    oof = np.zeros(len(F))
    for tr, te in GroupKFold(10).split(F, groups=F.day):
        oof[te] = lgb.LGBMRegressor(**prm).fit(F.iloc[tr][feats], F[target].iloc[tr].clip(-c.CLIP, c.CLIP)).predict(F.iloc[te][feats])
    return oof


def score(new, tag):
    e = (new - y) ** 2; jan = D.mo.to_numpy() == 1
    print(f"{tag:44s} all {np.sqrt(e.mean()):.2f} | Jan {np.sqrt(e[jan].mean()):.2f} | Jul {np.sqrt(e[~jan].mean()):.2f} | SSE {(e.sum() / base - 1) * 100:+.2f}%", flush=True)
    return e


res = {}
for name, feats in [("pass-1 big, no stage-1", FEATS_STP), ("pass-1 big + stage-1 (d_s1)", FEATS1)]:
    oof = cv(E, feats, "r", BIG)
    for s in (0.95, 1.0):
        new = p0.copy(); new[elig] = np.maximum(E.pred + s * oof, 0)
        score(new, f"{name} s={s}")
    res[name] = oof

# neighbour second pass on top of the better pass 1 (s = 1.0)
best = "pass-1 big + stage-1 (d_s1)"
oof1 = res[best]
D["t"] = takeoff_ts(D).to_numpy(); E["t"] = takeoff_ts(E).to_numpy()
corr_all = np.full(N, np.nan); corr_all[elig] = oof1
D = add_nb(D, corr_all)
for col in NB:
    E[col] = D[col].to_numpy()[elig]
E["corr"] = oof1
cur = p0.copy(); cur[elig] = np.maximum(E.pred + oof1, 0)
E["r2"] = y[elig] - cur[elig]
oof2 = cv(E, BASE2 + NB, "r2", dict(BIG, n_estimators=400, learning_rate=0.03, num_leaves=31))
new = cur.copy(); new[elig] = np.maximum(cur[elig] + oof2, 0)
score(cur, "pass-1 (+stage-1) s=1.0")
e = score(new, "pass-1 (+stage-1) + neighbour pass")

E["oof1"] = oof1; E["oof2"] = oof2
E["e0"] = (E.pred - E.y) ** 2; E["e1"] = (new[elig] - y[elig]) ** 2
E["apt"] = E.apt.astype(str)
print(E.groupby("apt").agg(n=("e0", "size"), base=("e0", lambda s: np.sqrt(s.mean())), new=("e1", lambda s: np.sqrt(s.mean())),
                           days_worse=("e0", lambda s: int((E.loc[s.index].groupby("day").apply(lambda g: g.e1.sum() > g.e0.sum())).sum()))).round(1).to_string())
print("days (all airports) where eligible-row SSE got worse:", int((E.groupby("day").apply(lambda g: g.e1.sum() > g.e0.sum())).sum()), "of", E.day.nunique())
E[["MVT_ID", "day", "apt", "y", "pred", "oof1", "oof2", "e0", "e1"]].to_parquet(sys.argv[3])

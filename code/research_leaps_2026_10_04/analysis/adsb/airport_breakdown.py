"""Per airport x evidence group gains for a corrector config (day-grouped CV OOF), saves the OOF."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, PARAMS, prep_validation
FEATS = FEATS_STP
D, E, elig = prep_validation(sys.argv[1])
oof = np.zeros(len(E))
for tr, te in GroupKFold(10).split(E, groups=E.day):
    oof[te] = lgb.LGBMRegressor(**PARAMS).fit(E.iloc[tr][FEATS], E.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(E.iloc[te][FEATS])
s = float(sys.argv[3]) if len(sys.argv) > 3 else 0.95
E["corr"] = s * oof
E["e0"] = (E.pred - E.y) ** 2; E["e1"] = (np.maximum(E.pred + E["corr"], 0) - E.y) ** 2
E["apt"] = E.apt.astype(str); E["grp"] = np.where(E.partial == 1, "partial", "matched")
E[["MVT_ID", "day", "apt", "grp", "stand_src", "y", "pred", "corr", "e0", "e1"]].to_parquet(sys.argv[2])
t = E.groupby(["apt", "grp"]).agg(n=("e0", "size"), base=("e0", lambda x: np.sqrt(x.mean())), new=("e1", lambda x: np.sqrt(x.mean())),
                                  dSSE_bn=("e0", lambda x: (E.loc[x.index, "e1"].sum() - x.sum()) / 1e9),
                                  days_worse=("e0", lambda x: int((E.loc[x.index].groupby("day").apply(lambda g: g.e1.sum() > g.e0.sum())).sum())))
print(t.round(2).to_string())
N = len(D); base = ((D.pred - D.y) ** 2).sum()
for excl in [[], ["LFPG", "LTFM"], ["LFPG", "LTFM", "LIRF"]]:
    k = ~E.apt.isin(excl)
    print(f"exclude {excl}: validation RMSE {np.sqrt((base - (E.e0 - E.e1)[k].sum()) / N):.2f}")

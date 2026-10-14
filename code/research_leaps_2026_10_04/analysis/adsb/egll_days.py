"""Per-day check at airports whose 2026 coverage is much richer than 2025 (EGLL, LEMD): does the correction hold on
the 2025 days when their coverage happened to be good?"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS, FEATS_ST, PARAMS, prep_validation
if "st" in sys.argv[3:]:
    FEATS = FEATS_ST
D, E, elig = prep_validation(sys.argv[1])
oof = np.zeros(len(E))
for tr, te in GroupKFold(10).split(E, groups=E.day):
    oof[te] = lgb.LGBMRegressor(**PARAMS).fit(E.iloc[tr][FEATS], E.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(E.iloc[te][FEATS])
E["corr"] = 0.9 * oof
E["e0"] = (E.pred - E.y) ** 2; E["e1"] = (np.maximum(E.pred + E["corr"], 0) - E.y) ** 2
E.to_parquet(sys.argv[2])
D["apt"] = D.apt.astype(str); E["apt"] = E.apt.astype(str)
for ap in ["EGLL", "LEMD", "LFPG"]:
    tot = D[D.apt == ap].groupby("day").size()
    g = E[E.apt == ap].groupby("day").agg(n=("e0", "size"), inbound=("stand_src", lambda s: (s == "inbound").sum()),
          rmse0=("e0", lambda s: np.sqrt(s.mean())), rmse1=("e1", lambda s: np.sqrt(s.mean())), mcorr=("corr", "mean"))
    g["cover"] = (g.n / tot.reindex(g.index)).round(2)
    g = g.sort_values("cover", ascending=False)
    hi = g[g.cover >= 0.3]
    print(f"\n{ap}: days {len(g)}, days with coverage >= 30%: {len(hi)}")
    if len(hi):
        w0 = (hi.rmse0 ** 2 * hi.n).sum() / hi.n.sum(); w1 = (hi.rmse1 ** 2 * hi.n).sum() / hi.n.sum()
        print(f"  high-coverage days pooled: rows {int(hi.n.sum())}, inbound {int(hi.inbound.sum())}, RMSE {np.sqrt(w0):.1f} -> {np.sqrt(w1):.1f}, days improved {(hi.rmse1 < hi.rmse0).sum()}/{len(hi)}")
    print(g.head(12).round(1).to_string())

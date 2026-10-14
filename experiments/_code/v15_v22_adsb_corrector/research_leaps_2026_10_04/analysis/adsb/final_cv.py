"""Day-grouped CV of the chosen v15 corrector: generic features (no airport id, no coverage density, + first-seen), L2."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS, FEATS_ST, FEATS_STP, PARAMS, prep_validation
if len(sys.argv) > 2:
    FEATS = {"st": FEATS_ST, "stp": FEATS_STP}[sys.argv[2]]
print("features:", len(FEATS))

D, E, elig = prep_validation(sys.argv[1])
oof = np.zeros(len(E))
for tr, te in GroupKFold(10).split(E, groups=E.day):
    oof[te] = lgb.LGBMRegressor(**PARAMS).fit(E.iloc[tr][FEATS], E.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(E.iloc[te][FEATS])
y = D.y.to_numpy(); p0 = D.pred.to_numpy(); e0 = (p0 - y) ** 2
ordm = ((D.y <= 7200) & (D.is_fill == 0)).to_numpy()
print(f"base: all {np.sqrt(e0.mean()):.2f} | ordinary {np.sqrt(e0[ordm].mean()):.2f}")
for s in [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]:
    new = p0.copy(); new[elig] = np.maximum(E.pred + s * oof, 0); e = (new - y) ** 2
    jan = D.mo.to_numpy() == 1
    print(f"s={s:.1f}: all {np.sqrt(e.mean()):.2f} | ordinary {np.sqrt(e[ordm].mean()):.2f} | Jan {np.sqrt(e[jan].mean()):.2f} "
          f"(base {np.sqrt(e0[jan].mean()):.2f}) | Jul {np.sqrt(e[~jan].mean()):.2f} (base {np.sqrt(e0[~jan].mean()):.2f}) | SSE {(e.sum() / e0.sum() - 1) * 100:+.2f}%")
E["corr"] = oof; E["e0"] = (E.pred - E.y) ** 2; E["e1"] = (np.maximum(E.pred + oof, 0) - E.y) ** 2
print("\nby evidence type:")
E["grp"] = E.stand_src.astype(str) + np.where(E.get("partial", pd.Series(0, index=E.index)) == 1, "+partial", "")
print(E.groupby("grp").agg(n=("e0", "size"), base=("e0", lambda s: np.sqrt(s.mean())), new=("e1", lambda s: np.sqrt(s.mean()))).round(1).to_string())
print("\ndays where the correction hurts (eligible-row SSE up):", int((E.groupby("day").apply(lambda g: g.e1.sum() > g.e0.sum())).sum()), "of", E.day.nunique())
print("airport-days hurt by > 5%:", int((E.groupby(["apt", "day"]).apply(lambda g: g.e1.sum() > 1.05 * g.e0.sum())).sum()),
      "of", E.groupby(["apt", "day"]).ngroups)
print("|correction| quantiles:", pd.Series(np.abs(oof)).quantile([.5, .9, .99, .999, 1]).round(0).to_dict())

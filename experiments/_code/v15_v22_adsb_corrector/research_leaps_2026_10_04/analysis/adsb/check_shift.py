"""Do test corrections stay within what validation supports?  Per airport x evidence type:
validation n, mean residual, mean OOF correction (day-CV)  vs  test n, mean correction (final model, shrink 0.9)."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS, FEATS_ST, PARAMS, add_stand, first_xy, prep_validation
if "st" in sys.argv[3:]:
    FEATS = FEATS_ST
D, E, _ = prep_validation(sys.argv[1])
oof = np.zeros(len(E))
for tr, te in GroupKFold(10).split(E, groups=E.day):
    oof[te] = lgb.LGBMRegressor(**PARAMS).fit(E.iloc[tr][FEATS], E.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(E.iloc[te][FEATS])
E["corr"] = oof; E["rc"] = E.r.clip(-c.CLIP, c.CLIP)
E["gain"] = (E.pred - E.y) ** 2 - (np.maximum(E.pred + oof, 0) - E.y) ** 2
X = pd.read_parquet(sys.argv[1]); C = pd.read_parquet(c.R + "blend_v13/rank_components_v13.parquet")
_, C["override"] = c.assemble(C, C.n.to_numpy())
T = add_stand(first_xy(c.add_features(C.merge(X[X.split == "rank"].drop(columns="split"), on="MVT_ID", how="left"))))
T = T[T.t_takeoff.notna() & ~T.override].copy()
mdl = lgb.LGBMRegressor(**PARAMS).fit(E[FEATS], E.rc)
T["corr"] = 0.9 * mdl.predict(T[FEATS])
for d in (E, T): d["apt"] = d.apt.astype(str)
va = E.groupby(["apt", "stand_src"]).agg(n_val=("r", "size"), resid_val=("rc", "mean"), corr_val=("corr", "mean"),
                                         gain_val_k=("gain", lambda s: s.mean() / 1e3))
te = T.groupby(["apt", "stand_src"]).agg(n_test=("corr", "size"), corr_test=("corr", "mean"), abs_test=("corr", lambda s: s.abs().mean()))
print(va.join(te, how="outer").round(1).to_string())

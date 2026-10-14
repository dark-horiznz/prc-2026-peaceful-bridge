"""Build peaceful-bridge_v17: v14 + pass-1 corrector (stand-aware, partial tracks, stage-1 estimate) + neighbour pass.

usage: python build_v17.py <features_425.parquet> <s1.parquet> <v17_oof.parquet> <out.parquet> [shrink=1.0]
- pass 1 fitted on all eligible Jan+Jul 2025 validation rows (FEATS1, BIG);
- pass 2 (neighbour regime) fitted on the same rows, its neighbour features built from pass-1 OOF corrections
  (v17_cv.py output), exactly as validated; on the ranking rows they come from pass-1 test corrections.
Left exactly as in v14: rows without ADS-B evidence, hard overrides, the 22 Rome hedge rows, LFPG and LTFM.
No ranking labels exist or are used.
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
import corrector as c
from corrector_cfg import add_stand, eligible, first_xy
from v17_lib import BIG, FEATS1, NB, BASE2, load_validation, add_s1, takeoff_ts, add_nb

feat_path, s1_path, oof_path, out_path = sys.argv[1:5]
SHRINK = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
V13 = "<downloads>/peaceful-bridge_v13.parquet"
V14 = "<downloads>/peaceful-bridge_v14.parquet"
EXCLUDE_APT = {"LFPG", "LTFM"}
P2 = dict(BIG, n_estimators=400, learning_rate=0.03, num_leaves=31)

# ---- validation: pass 1 and pass 2 training data
D, E, elig = load_validation(feat_path, s1_path)
m1 = lgb.LGBMRegressor(**BIG).fit(E[FEATS1], E.r.clip(-c.CLIP, c.CLIP))
O = pd.read_parquet(oof_path)[["MVT_ID", "oof1"]]
E["corr"] = E.MVT_ID.map(O.set_index("MVT_ID").oof1).to_numpy()
assert E["corr"].notna().all()
D["t"] = takeoff_ts(D).to_numpy()
corr_all = np.full(len(D), np.nan); corr_all[elig] = E["corr"].to_numpy()
D = add_nb(D, corr_all)
for col in NB:
    E[col] = D[col].to_numpy()[elig]
E["r2"] = E.y - np.maximum(E.pred + E["corr"], 0)
m2 = lgb.LGBMRegressor(**P2).fit(E[BASE2 + NB], E.r2.clip(-c.CLIP, c.CLIP))

# ---- ranking rows
X = pd.read_parquet(feat_path)
C = pd.read_parquet(c.R + "blend_v13/rank_components_v13.parquet")
pred_chk, C["override"] = c.assemble(C, C.n.to_numpy())
assert np.allclose(pred_chk, C.pred, atol=1e-4)
T = C.merge(X[X.split == "rank"].drop(columns="split"), on="MVT_ID", how="left")
assert len(T) == len(C) == 344841
T = add_s1(add_stand(first_xy(c.add_features(T))), pd.read_parquet(s1_path))
ev_t = eligible(T)                                   # every row with evidence (neighbour signal uses all of them)
T["corr"] = np.nan
T.loc[ev_t, "corr"] = m1.predict(T.loc[ev_t, FEATS1])
T["t"] = takeoff_ts(T).to_numpy()
T = add_nb(T, T["corr"].to_numpy())

v13 = pd.read_parquet(V13); v14 = pd.read_parquet(V14)
assert (v13.MVT_ID_mvt == v14.MVT_ID_mvt).all()
assert np.allclose(v13.TAXITIME_SEC_mvt, np.round(C.set_index("MVT_ID").pred.loc[v13.MVT_ID_mvt.astype("int64")].to_numpy()))
hedge_ids = set(v14.MVT_ID_mvt[v13.TAXITIME_SEC_mvt != v14.TAXITIME_SEC_mvt].astype("int64"))
assert len(hedge_ids) == 22
apply = ev_t & ~T.MVT_ID.isin(hedge_ids).to_numpy() & ~T.apt.astype(str).isin(EXCLUDE_APT).to_numpy()
corr2 = m2.predict(T.loc[apply, BASE2 + NB])
total = np.zeros(len(T))
total[apply] = SHRINK * (np.maximum(T.loc[apply, "pred"] + T.loc[apply, "corr"], 0) + corr2 - T.loc[apply, "pred"])
T["total"] = total

# ---- apply to v14
out = v14.copy()
ids = out.MVT_ID_mvt.astype("int64")
delta = ids.map(pd.Series(T["total"].to_numpy(), index=T.MVT_ID.astype("int64"))).fillna(0.0).to_numpy()
new = np.maximum(np.round(out.TAXITIME_SEC_mvt.to_numpy() + delta), 0).astype("int32")
out["TAXITIME_SEC_mvt"] = new
assert out.MVT_ID_mvt.equals(v14.MVT_ID_mvt) and out.dtypes.equals(v14.dtypes) and out.notna().all().all()
assert out.MVT_ID_mvt.is_unique and len(out) == 344841
assert (out.TAXITIME_SEC_mvt[ids.isin(hedge_ids)].to_numpy() == v14.TAXITIME_SEC_mvt[ids.isin(hedge_ids)].to_numpy()).all()
out.to_parquet(out_path, index=False)

changed = new != v14.TAXITIME_SEC_mvt.to_numpy()
print(f"shrink {SHRINK}: corrected rows {int(apply.sum()):,} ({apply.mean() * 100:.1f}%), changed {int(changed.sum()):,}, with stage-1 {int(T.loc[apply, 's1'].notna().sum()):,}")
print("|change| quantiles:", pd.Series(np.abs(delta[changed])).quantile([.5, .9, .99, .999, 1]).round(0).to_dict())
tab = T[apply].groupby("apt").agg(n=("total", "size"), mean=("total", "mean"), mean_abs=("total", lambda s: s.abs().mean()))
tab["share_of_airport"] = tab.n / T.groupby("apt").size().reindex(tab.index)
print(tab.round(2).to_string())
print(f"v14 mean {v14.TAXITIME_SEC_mvt.mean():.1f} -> v17 mean {out.TAXITIME_SEC_mvt.mean():.1f}; min {out.TAXITIME_SEC_mvt.min()}")
print("wrote", out_path)

"""Build peaceful-bridge_v15: v14 + ADS-B residual correction on matched ranking rows.

usage: python build_v15.py <features_all.parquet> <out.parquet> [shrink=0.9] [st|stp] [big]
  'st'  = stand-aware corrector (FEATS_ST; features built with STANDS=..., see build_stand_table.py) -> v16
  'stp' = stand-aware + partial tracks (FEATS_STP)
Corrector: corrector_cfg (L2 LightGBM; no airport id, no coverage-density features; first-seen position),
fitted once on all eligible Jan+Jul 2025 validation rows (day-grouped CV 315.12 -> 307.73 at shrink 0.9).
Rows left exactly as in v14: not ADS-B-matched, hard overrides (Rome no-AOBT rule, ARVT_3 < takeoff rule),
the 22 Rome hedge rows that v14 changed relative to v13, and all LFPG / LTFM rows.  No ranking labels exist or are used.
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
import corrector as c
from corrector_cfg import FEATS, FEATS_ST, FEATS_STP, PARAMS, add_stand, eligible, first_xy, prep_validation

feat_path, out_path = sys.argv[1], sys.argv[2]
SHRINK = float(sys.argv[3]) if len(sys.argv) > 3 else 0.9
if len(sys.argv) > 4:
    FEATS = {"st": FEATS_ST, "stp": FEATS_STP}[sys.argv[4]]
if "big" in sys.argv[5:]:      # 1500 trees, lr .02, 63 leaves, min_child 200 (validation 301.47 vs 301.90)
    PARAMS = dict(PARAMS, n_estimators=1500, learning_rate=0.02, num_leaves=63, min_child_samples=200)
V13 = "<downloads>/peaceful-bridge_v13.parquet"
V14 = "<downloads>/peaceful-bridge_v14.parquet"
# no validation gain at LFPG (worse on most 2025 days) and no training data at LTFM: left uncorrected
EXCLUDE_APT = {"LFPG", "LTFM"}

# ---- fit on validation
D, E, _ = prep_validation(feat_path)
mdl = lgb.LGBMRegressor(**PARAMS).fit(E[FEATS], E.r.clip(-c.CLIP, c.CLIP))

# ---- ranking frame from the v13 components
X = pd.read_parquet(feat_path)
C = pd.read_parquet(c.R + "blend_v13/rank_components_v13.parquet")
pred_chk, C["override"] = c.assemble(C, C.n.to_numpy())
assert np.allclose(pred_chk, C.pred, atol=1e-4)
T = C.merge(X[X.split == "rank"].drop(columns="split"), on="MVT_ID", how="left")
assert len(T) == len(C) == 344841
T = add_stand(first_xy(c.add_features(T)))

v13 = pd.read_parquet(V13); v14 = pd.read_parquet(V14)
assert (v13.MVT_ID_mvt == v14.MVT_ID_mvt).all()
assert np.allclose(v13.TAXITIME_SEC_mvt, np.round(C.set_index("MVT_ID").pred.loc[v13.MVT_ID_mvt.astype("int64")].to_numpy()))
hedge_ids = set(v14.MVT_ID_mvt[v13.TAXITIME_SEC_mvt != v14.TAXITIME_SEC_mvt].astype("int64"))
assert len(hedge_ids) == 22
elig = eligible(T) & ~T.MVT_ID.isin(hedge_ids).to_numpy() & ~T.apt.astype(str).isin(EXCLUDE_APT).to_numpy()
T["corr"] = 0.0
T.loc[elig, "corr"] = SHRINK * mdl.predict(T.loc[elig, FEATS])

# ---- apply to v14 (same rows, order and dtypes)
out = v14.copy()
ids = out.MVT_ID_mvt.astype("int64")
delta = ids.map(pd.Series(T["corr"].to_numpy(), index=T.MVT_ID.astype("int64"))).fillna(0.0).to_numpy()
new = np.maximum(np.round(out.TAXITIME_SEC_mvt.to_numpy() + delta), 0).astype("int32")
out["TAXITIME_SEC_mvt"] = new
assert out.MVT_ID_mvt.equals(v14.MVT_ID_mvt) and out.dtypes.equals(v14.dtypes) and out.notna().all().all()
assert out.MVT_ID_mvt.is_unique and len(out) == 344841
assert (out.TAXITIME_SEC_mvt[ids.isin(hedge_ids)].to_numpy() == v14.TAXITIME_SEC_mvt[ids.isin(hedge_ids)].to_numpy()).all()
out.to_parquet(out_path, index=False)

changed = new != v14.TAXITIME_SEC_mvt.to_numpy()
print(f"features {len(FEATS)}, trees {PARAMS['n_estimators']}, shrink {SHRINK}: corrected rows {int(elig.sum()):,} ({elig.mean() * 100:.1f}%), changed after rounding {int(changed.sum()):,}")
print("training rows", len(E), "| |change| quantiles:",
      pd.Series(np.abs(delta[changed])).quantile([.5, .9, .99, .999, 1]).round(0).to_dict())
tab = T[elig].groupby("apt").agg(n=("corr", "size"), mean=("corr", "mean"), mean_abs=("corr", lambda s: s.abs().mean()))
tab["share_of_airport"] = tab.n / T.groupby("apt").size().reindex(tab.index)
print(tab.round(2).to_string())
print(f"v14 mean {v14.TAXITIME_SEC_mvt.mean():.1f} -> v15 mean {out.TAXITIME_SEC_mvt.mean():.1f}; min {out.TAXITIME_SEC_mvt.min()}")
print("wrote", out_path)

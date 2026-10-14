"""Candidate from a new base-model run (e.g. v19 = v11 notebook + ADS-B features), validated end to end.

usage: python build_from_base.py <features_425.parquet> <run_dir> <out.parquet>
run_dir holds the notebook outputs validation_oof.parquet and rank_components.parquet.
Steps: (1) Kumo weight for the normal branch chosen on Jan+Jul validation (also checked month-swapped);
(2) ADS-B corrector (FEATS_STP, big model) refitted on the new base's OOF, day-grouped CV reported;
(3) ranking rows: new base + Kumo -> assembled -> v14's 22 Rome hedge values kept -> corrector on eligible rows
(not LFPG/LTFM, no hard override, not a hedge row).  Output in the template order of v14.
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, add_stand, eligible, first_xy, prep_validation
from v17_lib import BIG

feat_path, run_dir, out_path = sys.argv[1:4]
OOF = run_dir + "/validation_oof.parquet"; RANK = run_dir + "/rank_components.parquet"
EXCLUDE_APT = {"LFPG", "LTFM"}

# ---- (1) Kumo weight
V = pd.read_parquet(OOF)
K = pd.read_parquet(c.R + "kumo_blend/kumo_holdout.parquet").set_index("MVT_ID").loc[V.MVT_ID]
y = V.y.to_numpy(float); jan = (V.mo == 1).to_numpy()
grid = np.round(np.arange(0, 0.75, 0.05), 2); scores = {}
for w in grid:
    pr, _ = c.assemble(V, (1 - w) * V.n.to_numpy() + w * K.n_kumo.to_numpy())
    e = (pr - y) ** 2
    scores[w] = (np.sqrt(e.mean()), np.sqrt(e[jan].mean()), np.sqrt(e[~jan].mean()))
wj = min(grid, key=lambda w: scores[w][1]); wl = min(grid, key=lambda w: scores[w][2]); w_all = min(grid, key=lambda w: scores[w][0])
print("base OOF as delivered (pred col):", round(float(np.sqrt(((V.pred - y) ** 2).mean())), 2))
print("Kumo weight grid (all/Jan/Jul):", {float(w): tuple(round(x, 2) for x in s) for w, s in scores.items()})
print(f"best w all {w_all} | best on Jan {wj} | best on Jul {wl}")
KW = float(w_all)

# ---- (2) corrector CV on the new base
D, E, elig = prep_validation(feat_path, OOF, KW)
p0 = D.pred.to_numpy(); yv = D.y.to_numpy(); N = len(D)
print(f"new base + Kumo {KW}: validation RMSE {np.sqrt(((p0 - yv) ** 2).mean()):.2f} (v17 base was 315.12)")
oof = np.zeros(len(E))
for tr, te in GroupKFold(10).split(E, groups=E.day):
    oof[te] = lgb.LGBMRegressor(**BIG).fit(E.iloc[tr][FEATS_STP], E.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(E.iloc[te][FEATS_STP])
ok = ~E.apt.astype(str).isin(EXCLUDE_APT).to_numpy()
new = p0.copy(); idx = np.flatnonzero(elig)[ok]; new[idx] = np.maximum(E.pred.to_numpy()[ok] + oof[ok], 0)
e = (new - yv) ** 2; jv = D.mo.to_numpy() == 1
print(f"new base + corrector: validation RMSE {np.sqrt(e.mean()):.2f} | Jan {np.sqrt(e[jv].mean()):.2f} | Jul {np.sqrt(e[~jv].mean()):.2f}   (v17: 301.3)")

# ---- (3) ranking rows
mdl = lgb.LGBMRegressor(**BIG).fit(E[FEATS_STP], E.r.clip(-c.CLIP, c.CLIP))
C = pd.read_parquet(RANK)
KR = pd.read_parquet(c.R + "kumo_blend/kumo_rank.parquet").set_index("MVT_ID").loc[C.MVT_ID]
C["n"] = (1 - KW) * C.n.to_numpy() + KW * KR.n_kumo.to_numpy()
C["pred"], C["override"] = c.assemble(C, C.n.to_numpy())
X = pd.read_parquet(feat_path)
T = C.merge(X[X.split == "rank"].drop(columns="split"), on="MVT_ID", how="left")
assert len(T) == 344841
T = add_stand(first_xy(c.add_features(T)))
v13 = pd.read_parquet("<downloads>/peaceful-bridge_v13.parquet"); v14 = pd.read_parquet("<downloads>/peaceful-bridge_v14.parquet")
hedge = v14[v13.TAXITIME_SEC_mvt != v14.TAXITIME_SEC_mvt].assign(id=lambda d: d.MVT_ID_mvt.astype("int64")).set_index("id").TAXITIME_SEC_mvt
assert len(hedge) == 22
apply = eligible(T) & ~T.MVT_ID.isin(hedge.index).to_numpy() & ~T.apt.astype(str).isin(EXCLUDE_APT).to_numpy()
final = T.pred.to_numpy().copy()
final[apply] = np.maximum(final[apply] + mdl.predict(T.loc[apply, FEATS_STP]), 0)
fin = pd.Series(final, index=T.MVT_ID.astype("int64"))
fin.loc[hedge.index] = hedge.astype(float).values
out = v14.copy()
out["TAXITIME_SEC_mvt"] = np.maximum(np.round(out.MVT_ID_mvt.astype("int64").map(fin).to_numpy()), 0).astype("int32")
assert out.MVT_ID_mvt.equals(v14.MVT_ID_mvt) and out.dtypes.equals(v14.dtypes) and out.notna().all().all() and len(out) == 344841
out.to_parquet(out_path, index=False)
v17 = pd.read_parquet("<downloads>/peaceful-bridge_v17.parquet")
d = out.TAXITIME_SEC_mvt.to_numpy() - v17.TAXITIME_SEC_mvt.to_numpy()
print(f"wrote {out_path}: corrected {int(apply.sum()):,} rows; vs v17 RMS diff {np.sqrt((d ** 2).mean()):.1f} s, mean {d.mean():.1f} s; "
      f"hedge rows kept {bool((out.set_index(out.MVT_ID_mvt.astype('int64')).TAXITIME_SEC_mvt.loc[hedge.index] == hedge).all())}")

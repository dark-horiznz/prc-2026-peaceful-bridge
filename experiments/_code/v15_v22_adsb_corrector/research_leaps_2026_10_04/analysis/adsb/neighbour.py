"""Neighbour regime: do other departures' ADS-B corrections (same airport, nearby takeoff time) help?

usage: python neighbour.py <features_all_stp.parquet> <oof_stp.parquet>
Neighbour signal for a departure = mean OOF correction of ADS-B-eligible departures at the same airport with
takeoff within +-W minutes (itself excluded).  Corrections are predictions (no labels), so the signal exists at
test time too.  (a) unmatched rows: residual model with vs without neighbour features (day-grouped CV);
(b) eligible rows: second-pass model on top of their own correction, with vs without neighbour features.
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import PARAMS, prep_validation

D, E, elig = prep_validation(sys.argv[1])
O = pd.read_parquet(sys.argv[2])[["MVT_ID", "corr"]]
D = D.merge(O, on="MVT_ID", how="left")
D["apt"] = D.apt.astype(str)
D["mvt"] = D.mvt_ts.where(D.mvt_ts.notna(), np.nan)
A = pd.read_parquet("<scratch>", columns=["MVT_ID", "MVT_TIME_UTC"])
D = D.drop(columns=["mvt"]).merge(A, on="MVT_ID", how="left")
D["t"] = (D.MVT_TIME_UTC - pd.Timestamp("1970-01-01")).dt.total_seconds()


def nb_feats(D, W):
    """mean / count of neighbours' corrections within +-W s at the same airport (self excluded)."""
    m = np.full(len(D), np.nan); n = np.zeros(len(D))
    for ap, g in D.groupby("apt"):
        g = g.sort_values("t")
        t = g.t.to_numpy(); cv = g["corr"].to_numpy(); has = ~np.isnan(cv)
        cs = np.concatenate([[0], np.cumsum(np.where(has, cv, 0))]); cn = np.concatenate([[0], np.cumsum(has)])
        lo = np.searchsorted(t, t - W, "left"); hi = np.searchsorted(t, t + W, "right")
        s = cs[hi] - cs[lo] - np.where(has, cv, 0); k = cn[hi] - cn[lo] - has
        idx = D.index.get_indexer(g.index)
        m[idx] = np.where(k > 0, s / np.maximum(k, 1), np.nan); n[idx] = k
    return m, n


for W in (1200, 3600):
    D[f"nb_corr_{W}"], D[f"nb_n_{W}"] = nb_feats(D, W)
NB = ["nb_corr_1200", "nb_n_1200", "nb_corr_3600", "nb_n_3600"]
BASE = ["pred", "p", "d_n", "g_AOBT", "aobt_missing"]
y = D.y.to_numpy(); p0 = D.pred.to_numpy()
cur = p0.copy(); cur[elig] = np.maximum(p0[elig] + D["corr"].to_numpy()[elig], 0)     # v16-equivalent
base_sse = ((cur - y) ** 2).sum(); N = len(D)
print(f"v16-equivalent validation RMSE {np.sqrt(base_sse / N):.2f}")


def cv_resid(rows, feats, target):
    R = D[rows].reset_index()
    oof = np.zeros(len(R))
    for tr, te in GroupKFold(10).split(R, groups=R.day):
        mdl = lgb.LGBMRegressor(**dict(PARAMS, n_estimators=300)).fit(R.iloc[tr][feats], R[target].iloc[tr].clip(-c.CLIP, c.CLIP))
        oof[te] = mdl.predict(R.iloc[te][feats])
    return R["index"].to_numpy(), oof


# (a) unmatched rows (no ADS-B evidence), excluding LFPG/LTFM where neighbours barely exist
D["r_cur"] = y - cur
un = (~elig) & ~D.override.to_numpy() & D.day.notna().to_numpy()
for name, feats in [("control (base only)", BASE), ("+ neighbours", BASE + NB)]:
    idx, oof = cv_resid(un, feats, "r_cur")
    new = cur.copy(); new[idx] = np.maximum(cur[idx] + oof, 0)
    e_un0 = ((cur[idx] - y[idx]) ** 2).mean(); e_un1 = ((new[idx] - y[idx]) ** 2).mean()
    print(f"(a) unmatched rows {name:22s}: n={len(idx):,} RMSE {np.sqrt(e_un0):.1f} -> {np.sqrt(e_un1):.1f} | "
          f"all-rows RMSE {np.sqrt(((new - y) ** 2).sum() / N):.2f}")
    if name == "+ neighbours":
        T = pd.DataFrame({"apt": D.apt.to_numpy()[idx], "e0": (cur[idx] - y[idx]) ** 2, "e1": (new[idx] - y[idx]) ** 2,
                          "has_nb": D.nb_n_1200.to_numpy()[idx] > 0})
        print(T.groupby("apt").agg(n=("e0", "size"), with_nb=("has_nb", "mean"), base=("e0", lambda s: np.sqrt(s.mean())),
                                   new=("e1", lambda s: np.sqrt(s.mean()))).round(2).to_string())

# (b) eligible rows: second pass on top of their own correction
ev = elig.copy()
for name, feats in [("control (base + own corr)", BASE + ["corr"]), ("+ neighbours", BASE + ["corr"] + NB)]:
    idx, oof = cv_resid(ev, feats, "r_cur")
    new = cur.copy(); new[idx] = np.maximum(cur[idx] + oof, 0)
    print(f"(b) eligible rows {name:26s}: RMSE {np.sqrt(((cur[idx] - y[idx]) ** 2).mean()):.1f} -> "
          f"{np.sqrt(((new[idx] - y[idx]) ** 2).mean()):.1f} | all-rows {np.sqrt(((new - y) ** 2).sum() / N):.2f}")

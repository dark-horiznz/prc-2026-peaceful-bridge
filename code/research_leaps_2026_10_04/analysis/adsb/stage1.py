"""Stage 1: label taxi time from ADS-B evidence + NM clocks, trained on 2025 months other than January and July.

usage: python stage1.py <features_other_months.parquet> <features_janjul_and_rank.parquet> <out.parquet> [apt]
(both paths may be the same all-days file; training rows are always the non-January/July 2025 rows)
'apt' adds the airport as a categorical feature; 'noNM' uses ADS-B evidence only (no NM clocks).
No base-model predictions are needed, so every labelled 2025 month with ADS-B can be used.  Because January and
July are never trained on, its predictions for those months are out-of-sample and can feed the stage-2 corrector
(validated on Jan+Jul) without leakage; the same model scores the 2026 ranking rows.
Writes MVT_ID, s1 (predicted taxi time, s) for every row with ADS-B evidence in the second file.
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from corrector_cfg import ARP

CACHE = "<scratch>"
ADSB = ["taxi_left", "taxi_at_stand", "taxi_first", "turn_min", "taxi_left_st", "taxi_at_st", "unc", "unc_st",
        "rest_dur", "src", "gs_first", "dt_takeoff", "match_cs", "first_dx", "first_dy", "path_left",
        "first_to_takeoff", "d_first_st", "d_rest_st", "st_dist_min", "st_known", "partial", "gap_end"]
NM = ["g_AOBT", "g_SCHED", "g_EOBT", "aobt_missing"]
FEATS = ADSB + NM
PARAMS = dict(n_estimators=1500, learning_rate=0.03, num_leaves=63, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, objective="regression", verbose=-1)


def prep(X, A):
    D = X.merge(A, on="MVT_ID", how="left")
    D = D[D.t_takeoff.notna() | (D.get("partial", 0) == 1)].copy()
    D["src"] = D.stand_src.map({"inbound": 2, "static": 1, "none": 0}).astype(float)
    D["match_cs"] = D.match_cs.astype(float)
    D["unc"] = D.t_left - D.t_at_stand
    a = D.ADEP.astype(str); lat0 = a.map(lambda k: ARP[k][0]).astype(float); lon0 = a.map(lambda k: ARP[k][1]).astype(float)
    D["first_dy"] = (D.first_lat - lat0) * 111320
    D["first_dx"] = (D.first_lon - lon0) * 111320 * np.cos(np.radians(lat0))
    D["g_AOBT"] = (D.MVT_TIME_UTC - D.AOBT_3_f).dt.total_seconds()
    D["g_SCHED"] = (D.MVT_TIME_UTC - D.SCHED_TIME_UTC).dt.total_seconds()
    D["g_EOBT"] = (D.MVT_TIME_UTC - D.EOBT_1_f).dt.total_seconds()
    D["aobt_missing"] = D.AOBT_3_f.isna().astype(float)
    for col in ADSB:
        if col not in D.columns:
            D[col] = np.nan
    return D


if __name__ == "__main__":
    other_path, target_path, out_path = sys.argv[1:4]
    A = pd.read_parquet(CACHE, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "AOBT_3_f",
                                        "EOBT_1_f", "TAXITIME_SEC", "split"])
    A = A[A.PHASE == "DEP"].drop(columns="PHASE")
    Xo = pd.read_parquet(other_path); Xt = pd.read_parquet(target_path)
    Tr = prep(Xo, A.drop(columns="split"))
    Tr = Tr[(Tr.split == "train") & ~Tr.MVT_TIME_UTC.dt.month.isin([1, 7]) & Tr.TAXITIME_SEC.between(1, 7200)]
    print(f"stage-1 training rows: {len(Tr):,} from {Tr.MVT_TIME_UTC.dt.date.nunique()} days")
    feats = (ADSB if "noNM" in sys.argv[4:] else FEATS) + (["apt_c"] if "apt" in sys.argv[4:] else [])
    cats = sorted(A.ADEP.astype(str).unique())
    Tr["apt_c"] = pd.Categorical(Tr.ADEP.astype(str), categories=cats)
    mdl = lgb.LGBMRegressor(**PARAMS).fit(Tr[feats], Tr.TAXITIME_SEC)
    Te = prep(Xt, A.drop(columns="split"))
    Te = Te[(Te.split == "rank") | Te.MVT_TIME_UTC.dt.month.isin([1, 7])]       # Jan+Jul 2025 and the ranking rows
    Te["apt_c"] = pd.Categorical(Te.ADEP.astype(str), categories=cats)
    Te["s1"] = mdl.predict(Te[feats])
    Te[["MVT_ID", "s1"]].to_parquet(out_path)
    # out-of-sample check on Jan+Jul 2025 rows (never trained on; labels exist there)
    v = Te[(Te.split == "train") & Te.TAXITIME_SEC.between(1, 7200)]
    print(f"stage-1 on Jan+Jul 2025 rows with ADS-B (label <= 2 h): n={len(v):,}  RMSE {np.sqrt(((v.s1 - v.TAXITIME_SEC) ** 2).mean()):.1f}")
    imp = pd.Series(mdl.booster_.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("top features by gain:", (imp / imp.sum()).round(3).head(10).to_dict())

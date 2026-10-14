"""Corrector + airport-specific ADS-B lag feature (label - ADS-B stand-exit taxi is a stable per-airport constant in 2025:
EHAM ~0, LSZH 38, LEBL 44, EDDM 55, EDDF 65, LEMD 118, EGLL 207, LIRF 455).  Lags from the 10 non-validation months.
Compares the v18 recipe with and without d_lag_st / d_lag_twy (OPDI first-taxiway lag) features.  Day-grouped CV."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adsb"))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, prep_validation
from v17_lib import BIG
feat_path, op25 = sys.argv[1:3]
W = 3606.0
CACHE = "<scratch>"
OF = ["o_linked", "d_o_first", "d_o_grd1", "d_o_twy1", "d_o_park", "d_o_rwy", "o_park_use", "o_grd1_park", "o_grd1_use",
      "o_n_twy", "o_n_rwy", "o_n_park", "o_ref_eq", "o_n_ev"]
A = pd.read_parquet(CACHE, columns=["MVT_ID", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "TAXITIME_SEC", "split", "ADEP"])
X = pd.read_parquet(feat_path, columns=["MVT_ID", "taxi_left_st", "split"])
L = X[X.split == "train"].merge(A, on="MVT_ID")
L = L[L.taxi_left_st.notna() & (L.TAXITIME_SEC <= 7200) & ~L.MVT_TIME_UTC.dt.month.isin([1, 7])]
LAG = (L.TAXITIME_SEC - L.taxi_left_st).groupby(L.ADEP.astype(str)).median()
O = pd.read_parquet(op25)
LO = O.merge(A, on="MVT_ID"); LO = LO[LO.o_taxi_twy1.notna() & (LO.TAXITIME_SEC <= 7200)]
LAGT = (LO.TAXITIME_SEC - LO.o_taxi_twy1).groupby(LO.apt.astype(str)).median()   # Jan/Jul 2025 only (no other months matched)
print("ADS-B lag:", LAG.round(0).to_dict()); print("OPDI twy lag:", LAGT.round(0).to_dict())
D, _, elig0 = prep_validation(feat_path)
D = D.merge(O.drop(columns=["split", "apt"]), on="MVT_ID", how="left").merge(A[["MVT_ID", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC"]], on="MVT_ID", how="left")
gL = (D.MVT_TIME_UTC - D.LOBT_f).dt.total_seconds().to_numpy()
s_out = ((D.SCHED_TIME_UTC - D.LOBT_f).dt.total_seconds().abs() > W).to_numpy()
m = s_out & ~D.override.to_numpy() & (D.p.to_numpy() > 0)
pred = D.pred.to_numpy().copy(); pred[m] = np.maximum(D.n.to_numpy()[m], 0); D["pred"] = pred
for k in ["taxi_left", "taxi_at_stand", "taxi_first", "turn_min"]:
    D["d_" + k] = D[k] - D.pred
D["d_taxi_left_st"] = D.taxi_left_st - D.pred; D["d_taxi_at_st"] = D.taxi_at_st - D.pred; D["d_n"] = D.n - D.pred
for k in ["first", "grd1", "twy1", "park", "rwy"]:
    D[f"d_o_{k}"] = D[f"o_taxi_{k}"] - D.pred
apt = D.apt.astype(str).to_numpy()
D["d_lag_st"] = D.taxi_left_st + pd.Series(apt).map(LAG).to_numpy() - D.pred
D["d_lag_twy"] = D.o_taxi_twy1 + pd.Series(apt).map(LAGT).to_numpy() - D.pred
y = D.y.to_numpy(); jan = D.mo.to_numpy() == 1
op_ev = (D.o_taxi_grd1.notna() | D.o_taxi_twy1.notna()).to_numpy() & ~D.override.to_numpy()
elig = elig0 | (op_ev & (apt != "LIRF"))
clipf = lambda p: np.where(np.isnan(gL), p, np.clip(p, np.maximum(gL - W, 0), gL + W))
for tag, feats in [("v18 recipe", FEATS_STP + OF), ("+ airport-lag features", FEATS_STP + OF + ["d_lag_st", "d_lag_twy"])]:
    G = D[elig].reset_index(drop=True); r = (G.y - G.pred).clip(-c.CLIP, c.CLIP); oof = np.zeros(len(G))
    for tr, te in GroupKFold(10).split(G, groups=G.day):
        oof[te] = lgb.LGBMRegressor(**BIG).fit(G.iloc[tr][feats], r.iloc[tr]).predict(G.iloc[te][feats])
    new = D.pred.to_numpy().copy(); ok = ~np.isin(apt[elig], ["LFPG", "LTFM"]); idx = np.flatnonzero(elig)[ok]
    new[idx] = np.maximum(G.pred.to_numpy()[ok] + oof[ok], 0); new = clipf(new)
    e = (new - y) ** 2
    print(f"{tag:28s} all {np.sqrt(e.mean()):.2f} | Jan {np.sqrt(e[jan].mean()):.2f} | Jul {np.sqrt(e[~jan].mean()):.2f} | " +
          " ".join(f"{a} {np.sqrt(e[apt == a].mean()):.1f}" for a in ["EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LSZH"]), flush=True)

"""Which airports should the ADS-B/OPDI corrector leave alone?  Day-grouped CV on the v18 recipe, varying the exclusion set."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adsb"))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, prep_validation
from v17_lib import BIG
import importlib.util
spec = importlib.util.spec_from_file_location("b3", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_round3_base.py"))
feat_path, op25 = sys.argv[1:3]
W = 3606.0
CACHE = "<scratch>"
OF = ["o_linked", "d_o_first", "d_o_grd1", "d_o_twy1", "d_o_park", "d_o_rwy", "o_park_use", "o_grd1_park", "o_grd1_use",
      "o_n_twy", "o_n_rwy", "o_n_park", "o_ref_eq", "o_n_ev"]
FE = FEATS_STP + OF
A = pd.read_parquet(CACHE, columns=["MVT_ID", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC"])
D, _, elig0 = prep_validation(feat_path)
D = D.merge(pd.read_parquet(op25).drop(columns=["split", "apt"]), on="MVT_ID", how="left").merge(A, on="MVT_ID", how="left")
gL = (D.MVT_TIME_UTC - D.LOBT_f).dt.total_seconds().to_numpy()
s_out = ((D.SCHED_TIME_UTC - D.LOBT_f).dt.total_seconds().abs() > W).to_numpy()
m = s_out & ~D.override.to_numpy() & (D.p.to_numpy() > 0)
pred = D.pred.to_numpy().copy(); pred[m] = np.maximum(D.n.to_numpy()[m], 0); D["pred"] = pred
for k in ["taxi_left", "taxi_at_stand", "taxi_first", "turn_min"]:
    D["d_" + k] = D[k] - D.pred
D["d_taxi_left_st"] = D.taxi_left_st - D.pred; D["d_taxi_at_st"] = D.taxi_at_st - D.pred; D["d_n"] = D.n - D.pred
for k in ["first", "grd1", "twy1", "park", "rwy"]:
    D[f"d_o_{k}"] = D[f"o_taxi_{k}"] - D.pred
y = D.y.to_numpy(); apt = D.apt.astype(str).to_numpy(); jan = D.mo.to_numpy() == 1
op_any = (D.o_linked == 1).to_numpy() & ~D.override.to_numpy()
op_ev = (D.o_taxi_grd1.notna() | D.o_taxi_twy1.notna()).to_numpy() & ~D.override.to_numpy()
clipf = lambda p: np.where(np.isnan(gL), p, np.clip(p, np.maximum(gL - W, 0), gL + W))
for tag, elig, exc in [("v18 rows, exclude LFPG+LTFM", elig0 | (op_ev & (apt != "LIRF")), {"LFPG", "LTFM"}),
                       ("v18 rows, exclude LTFM only", elig0 | (op_ev & (apt != "LIRF")), {"LTFM"}),
                       ("+ OPDI-linked rows (runway-only evidence), excl LFPG+LTFM", elig0 | (op_any & (apt != "LIRF")), {"LFPG", "LTFM"}),
                       ("+ OPDI-linked rows, excl LTFM", elig0 | (op_any & (apt != "LIRF")), {"LTFM"})]:
    G = D[elig].reset_index(drop=True); r = (G.y - G.pred).clip(-c.CLIP, c.CLIP); oof = np.zeros(len(G))
    for tr, te in GroupKFold(10).split(G, groups=G.day):
        oof[te] = lgb.LGBMRegressor(**BIG).fit(G.iloc[tr][FE], r.iloc[tr]).predict(G.iloc[te][FE])
    new = D.pred.to_numpy().copy(); ok = ~np.isin(apt[elig], list(exc)); idx = np.flatnonzero(elig)[ok]
    new[idx] = np.maximum(G.pred.to_numpy()[ok] + oof[ok], 0); new = clipf(new)
    e = (new - y) ** 2; e0 = (clipf(D.pred.to_numpy()) - y) ** 2
    lf = apt == "LFPG"
    print(f"{tag:60s} all {np.sqrt(e.mean()):.2f} | Jan {np.sqrt(e[jan].mean()):.2f} | Jul {np.sqrt(e[~jan].mean()):.2f} | "
          f"LFPG ordinary(y<=7200) {np.sqrt(e[lf & (y <= 7200)].mean()):.1f} (uncorrected {np.sqrt(e0[lf & (y <= 7200)].mean()):.1f}) | rows {elig.sum():,}", flush=True)

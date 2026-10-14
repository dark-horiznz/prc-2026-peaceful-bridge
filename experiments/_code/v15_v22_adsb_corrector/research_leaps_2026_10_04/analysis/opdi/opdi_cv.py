"""Does OPDI (OpenSky-derived ground events) add to the v17 ADS-B corrector?  Day-grouped CV on Jan+Jul 2025.

usage: python opdi_cv.py <features_425.parquet> <opdi_match_2025.parquet>
Base = v13 validation rebuild (315.12); v17 config (FEATS_STP, BIG, adsb.lol-eligible rows, LFPG/LTFM untouched) = ~301.3.
Variants: (a) same rows + OPDI features; (b) rows with adsb.lol OR OPDI ground evidence + OPDI features.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adsb"))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, prep_validation
from v17_lib import BIG

feat_path, op_path = sys.argv[1:3]
D, E0, elig0 = prep_validation(feat_path)
O = pd.read_parquet(op_path).drop(columns=["split", "apt"])
D = D.merge(O, on="MVT_ID", how="left"); assert len(D) == len(E0) + (~elig0).sum()
for k in ["first", "grd1", "twy1", "park", "rwy"]:
    D[f"d_o_{k}"] = D[f"o_taxi_{k}"] - D.pred
OF = ["o_linked", "d_o_first", "d_o_grd1", "d_o_twy1", "d_o_park", "d_o_rwy", "o_park_use", "o_grd1_park", "o_grd1_use",
      "o_n_twy", "o_n_rwy", "o_n_park", "o_ref_eq", "o_n_ev"]
apt = D.apt.astype(str).to_numpy()
EXC = np.isin(apt, ["LFPG", "LTFM"])
op_ev = (D.o_taxi_grd1.notna() | D.o_taxi_twy1.notna()).to_numpy()
y = D.y.to_numpy(); p0 = D.pred.to_numpy(); base = ((p0 - y) ** 2).sum(); N = len(D); jan = D.mo.to_numpy() == 1
print(f"base {np.sqrt(base / N):.2f}; adsb-eligible {elig0.sum():,}; OPDI ground evidence {op_ev.sum():,}; "
      f"OPDI-only (not adsb-eligible, not override) {(op_ev & ~elig0 & ~D.override.to_numpy()).sum():,}")
print("OPDI ground evidence share by airport (validation):", pd.Series(op_ev).groupby(apt).mean().round(3).to_dict())


def run(elig, feats, tag):
    F = D[elig].reset_index(drop=True); F["r"] = F.y - F.pred
    oof = np.zeros(len(F))
    for tr, te in GroupKFold(10).split(F, groups=F.day):
        oof[te] = lgb.LGBMRegressor(**BIG).fit(F.iloc[tr][feats], F.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(F.iloc[te][feats])
    new = p0.copy(); ok = ~EXC[elig]; idx = np.flatnonzero(elig)[ok]
    new[idx] = np.maximum(F.pred.to_numpy()[ok] + oof[ok], 0)
    e = (new - y) ** 2
    print(f"{tag:46s} all {np.sqrt(e.mean()):.2f} | Jan {np.sqrt(e[jan].mean()):.2f} | Jul {np.sqrt(e[~jan].mean()):.2f} | SSE {(e.sum() / base - 1) * 100:+.2f}%", flush=True)
    for a in ["EDDF", "LSZH", "EHAM", "LEBL", "LEMD", "EGLL", "EDDM"]:
        m = apt == a
        print(f"   {a}: {np.sqrt(((p0 - y) ** 2)[m].mean()):.1f} -> {np.sqrt(e[m].mean()):.1f}", end="")
    print()
    return new


elig1 = (elig0 | (op_ev & ~D.override.to_numpy()))
v17 = run(elig0, FEATS_STP, "v17 config (adsb.lol rows, FEATS_STP)")
va = run(elig0, FEATS_STP + OF, "(a) same rows + OPDI features")
vb = run(elig1, FEATS_STP + OF, "(b) adsb.lol or OPDI rows + OPDI features")
pd.DataFrame({"MVT_ID": D.MVT_ID, "v17": v17, "a": va, "b": vb, "y": y, "apt": apt, "day": D.day}).to_parquet(
    os.path.join(os.path.dirname(op_path), "opdi_cv_oof.parquet"))

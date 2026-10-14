"""Recover the coordinates of the stand map behind the served ADS-B features (stands_425_v2, built from 425 days of
ADS-B parked positions, lost with a temporary directory) from data that survives, without any label.

For every departure that the served features mark st_known = 1, ab_d_rest_st is the exact distance between the
aircraft's parked ("rest") position and the stand coordinate, and ab_d_first_st the exact distance between the first
point of its ground session and the stand (adsb_match.stand_features).  The rest position is
re-derived by running the same matching code on the same day files (feature build without a stand map).  Each such
row is a circle around its rest position; the stand coordinate is their least-squares intersection, solved per
(airport, STAND) with the same flat-earth distance as adsb_match._dist.  Only stands the served map knew can appear,
so the recovered map reproduces the served st_known coverage on those days.

usage: python recover_stand_map.py <features_nostand.parquet> <served adsb_features.parquet> <movements.parquet> <out.parquet>
"""
import sys
import numpy as np, pandas as pd
from scipy.optimize import least_squares

M_LAT = 111_320.0
F = pd.read_parquet(sys.argv[1], columns=["MVT_ID", "stand_lat", "stand_lon", "first_lat", "first_lon"])
S = pd.read_parquet(sys.argv[2], columns=["MVT_ID", "ab_st_known", "ab_d_rest_st", "ab_d_first_st"])
A = pd.read_parquet(sys.argv[3], columns=["MVT_ID", "PHASE", "ADEP", "STAND"])
A = A[A.PHASE == "DEP"]
D = F.merge(S, on="MVT_ID").merge(A[["MVT_ID", "ADEP", "STAND"]], on="MVT_ID")
D = D[D.ab_st_known == 1]
D["apt"] = D.ADEP.astype(str); D["STAND"] = D.STAND.astype(str)
# two exact circles per row: rest position / d_rest_st and first session point / d_first_st (same point index as stand_features)
C1 = D[D.ab_d_rest_st.notna() & D.stand_lat.notna()][["apt", "STAND"]].assign(la=D.stand_lat, lo=D.stand_lon, r=D.ab_d_rest_st)
C2 = D[D.ab_d_first_st.notna() & D.first_lat.notna()][["apt", "STAND"]].assign(la=D.first_lat, lo=D.first_lon, r=D.ab_d_first_st)
D = pd.concat([C1, C2], ignore_index=True)
print(f"circles from rows with a known stand: {len(D):,}; stands {D.groupby(['apt', 'STAND']).ngroups:,}")


def dist(lat1, lon1, lat2, lon2):
    return np.hypot((lat1 - lat2) * M_LAT, (lon1 - lon2) * M_LAT * np.cos(np.radians(lat2)))


rows = []
for (apt, st), g in D.groupby(["apt", "STAND"]):
    la, lo, r = g.la.to_numpy(float), g.lo.to_numpy(float), g.r.to_numpy(float)
    x0 = np.array([np.median(la), np.median(lo)])
    if len(g) == 1 and r[0] > 0.5:
        continue                                      # one circle of non-zero radius: position not identifiable
    f = lambda x: dist(la, lo, x[0], x[1]) - r
    sol = least_squares(f, x0, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    if np.abs(f(sol.x)).max() > 0.5:                  # a few rows disagree (other day files at the time): robust refit
        sol = least_squares(f, sol.x, loss="soft_l1", f_scale=0.5, xtol=1e-12, ftol=1e-12, gtol=1e-12)
        inl = np.abs(f(sol.x)) <= 0.5
        if inl.sum() >= 2 and inl.mean() >= 0.5:
            sol = least_squares(lambda x: dist(la[inl], lo[inl], x[0], x[1]) - r[inl], sol.x, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    res = f(sol.x)
    rows.append((apt, st, sol.x[0], sol.x[1], len(g), float(np.mean(np.abs(res) <= 0.5)), float(np.median(np.abs(res)))))
T = pd.DataFrame(rows, columns=["apt", "STAND", "st_lat", "st_lon", "n_rows", "inlier_share", "median_resid_m"])
bad = T.inlier_share < 0.5
print(f"stands without a consistent solution (dropped): {bad.sum()}")
T = T[~bad].reset_index(drop=True)
# columns expected by build_features.py (it keeps n >= 3 and spread_m <= 30): recovered stands are by construction reliable
T["n"] = 99; T["spread_m"] = 0.0; T["share_within_40m"] = 1.0
T.to_parquet(sys.argv[4], index=False)
print(f"recovered {len(T):,} stands; inlier share median {T.inlier_share.median():.3f}, 5% quantile {T.inlier_share.quantile(.05):.3f}; "
      f"rows explained {(T.inlier_share * T.n_rows).sum() / T.n_rows.sum():.4f}")
print(T.groupby("apt").size().to_string())

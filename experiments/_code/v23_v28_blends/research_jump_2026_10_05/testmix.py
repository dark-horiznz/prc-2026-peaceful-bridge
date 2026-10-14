"""Expected ordinary-label (y <= 7200) MSE on the 2026 ranking mix from a validation file.

Each validation row is weighted so that (airport x evidence group) shares match the ranking set; evidence groups:
stand (ADS-B stand exit seen), adsb (other ADS-B evidence), opdi (OPDI only), none.  Tails (labels > 2 h) are not
estimated here: they are a lottery dominated by a few Rome rows.
usage (module): from testmix import score; score(val_df, pred_col)  -> dict(est_mse, est_rmse, by_airport)
"""
import numpy as np, pandas as pd

R = "<scratch>"
P3 = R + "83432f18-1b60-4ae6-8e20-7e603dde2c40/scratchpad/"
_EV = None


def evidence():
    global _EV
    if _EV is None:
        F = pd.read_parquet(R + "6374282e-a56e-4c46-b540-df32154fdb80/scratchpad/adsb_full/features_425_v2.parquet",
                            columns=["MVT_ID", "split", "t_takeoff", "partial", "taxi_left_st"])
        O = pd.concat([pd.read_parquet(P3 + "opdi/match_all2025n.parquet", columns=["MVT_ID", "o_taxi_grd1", "o_taxi_twy1"]),
                       pd.read_parquet(P3 + "opdi/match_2026n.parquet", columns=["MVT_ID", "o_taxi_grd1", "o_taxi_twy1"])]).drop_duplicates("MVT_ID")
        F = F.merge(O, on="MVT_ID", how="left")
        F["evg"] = np.where(F.taxi_left_st.notna(), "stand", np.where(F.t_takeoff.notna() | (F.partial == 1), "adsb",
                            np.where(F.o_taxi_grd1.notna() | F.o_taxi_twy1.notna(), "opdi", "none")))
        A = pd.read_parquet("<scratch>", columns=["MVT_ID", "ADEP", "PHASE"])
        _EV = A[A.PHASE == "DEP"][["MVT_ID", "ADEP"]].merge(F[["MVT_ID", "split", "evg"]], on="MVT_ID", how="left")
        _EV["evg"] = _EV.evg.fillna("none")
    return _EV


def score(V, col, months=None):
    E = evidence()
    X = V[["MVT_ID", "y", col] + (["mo"] if "mo" in V.columns else [])].merge(E[["MVT_ID", "ADEP", "evg"]], on="MVT_ID", how="left")
    if months is not None:
        X = X[X.mo.isin(months)]
    X = X[X.y <= 7200]
    X["e"] = (X[col] - X.y) ** 2
    T = E[E.split == "rank"].groupby(["ADEP", "evg"]).size()
    g = X.groupby(["ADEP", "evg"]).e.mean(); ga = X.groupby("ADEP").e.mean()
    tot = 0.0; by = {}
    for (a, e), n in T.items():
        m = g.get((a, e), np.nan)
        if not np.isfinite(m): m = ga.get(a, np.nan)
        tot += n * m; by[a] = by.get(a, 0) + n * m
    N = T.sum()
    return {"est_mse": tot / N, "est_rmse": float(np.sqrt(tot / N)), "by_airport": {k: round(v / N) for k, v in sorted(by.items(), key=lambda kv: -kv[1])}}

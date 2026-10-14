"""Corrector variants, same grouped-by-day CV as corrector.py, s = 1."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
import corrector as c
V = pd.read_parquet(c.R + "kaggle_v11/validation_oof.parquet")
K = pd.read_parquet(c.R + "kumo_blend/kumo_holdout.parquet").set_index("MVT_ID").loc[V.MVT_ID]
V["n"] = 0.7 * V.n.to_numpy() + 0.3 * K.n_kumo.to_numpy()
V["pred"], V["override"] = c.assemble(V, V.n.to_numpy())
X = pd.read_parquet(sys.argv[1]); X = X[X.split == "train"].drop(columns=["split"])
A = pd.read_parquet("<scratch>", columns=["MVT_ID", "RUNWAY", "STAND", "MVT_TIME_UTC"])
D = V.merge(X, on="MVT_ID", how="left").merge(A, on="MVT_ID", how="left")
D = c.add_features(D); D["r"] = D.y - D.pred
D["hour"] = D.MVT_TIME_UTC.dt.hour; D["month"] = D.mo.astype(float)
D["rwy"] = pd.Categorical(D.apt.astype(str) + "_" + D.RUNWAY.astype(str))
ARP = {"EDDF": (50.0333, 8.5706), "EDDM": (48.3538, 11.7861), "EGLL": (51.4700, -0.4543), "EHAM": (52.3086, 4.7639),
       "LEBL": (41.2971, 2.0785), "LEMD": (40.4719, -3.5626), "LFPG": (49.0097, 2.5479), "LIRF": (41.8003, 12.2389),
       "LTFM": (41.2753, 28.7519), "LSZH": (47.4647, 8.5492)}
a = D.apt.astype(str)
D["first_dy"] = (D.first_lat - a.map(lambda k: ARP[k][0])) * 111320
D["first_dx"] = (D.first_lon - a.map(lambda k: ARP[k][1])) * 111320 * np.cos(np.radians(a.map(lambda k: ARP[k][0])))
elig = (D.t_takeoff.notna() & ~D.override).to_numpy()
E = D[elig].reset_index(drop=True)
base = ((D.pred - D.y) ** 2).sum(); n = len(D)
noden = [f for f in c.ADSB_F if f not in ("n_pts", "max_gap")]
FIRST = ["first_dx", "first_dy", "path_left", "first_to_takeoff"]
variants = {
    "current": c.BASE_F + c.ADSB_F,
    "no_density(n_pts,max_gap)": c.BASE_F + noden,
    "+context(hour,month,runway,stand_latlon)": c.BASE_F + c.ADSB_F + ["hour", "month", "rwy", "stand_lat", "stand_lon"],
    "no_density+context": c.BASE_F + noden + ["hour", "month", "rwy", "stand_lat", "stand_lon"],
    "+first_seen": c.BASE_F + c.ADSB_F + FIRST,
    "+first_seen+context": c.BASE_F + c.ADSB_F + FIRST + ["hour", "month", "rwy", "stand_lat", "stand_lon"],
}
for name, feats in variants.items():
    oof = c.cv(E, feats, E.day)
    new = D.pred.to_numpy().copy(); new[elig] = np.maximum(E.pred + oof, 0)
    sse = ((new - D.y) ** 2).sum()
    print(f"{name:42s} all RMSE {np.sqrt(sse / n):.2f}  SSE {(sse / base - 1) * 100:+.2f}%", flush=True)

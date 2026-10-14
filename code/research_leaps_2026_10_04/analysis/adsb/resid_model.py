"""Leave-one-day-out LightGBM residual model: ADS-B evidence corrects our OOF prediction (labelled days)."""
import sys, pandas as pd, numpy as np, lightgbm as lgb
X = pd.read_parquet(sys.argv[1])
X["unc"] = X.t_left - X.t_at_stand
X["r"] = X.y - X.pred
for c in ["taxi_left", "taxi_at_stand", "taxi_first"]:
    X["d_" + c] = X[c] - X.pred          # evidence relative to our prediction
X["src"] = X.stand_src.map({"inbound": 2, "static": 1, "none": 0}).fillna(-1)
X["apt_c"] = X.apt.astype("category"); X["match_cs"] = X.match_cs.astype(float)
F = ["d_taxi_left", "d_taxi_at_stand", "d_taxi_first", "unc", "rest_dur", "src", "gs_first", "n_pts", "max_gap",
     "dt_takeoff", "match_cs", "apt_c", "pred"]
oof = np.zeros(len(X))
for d in X.day.unique():
    tr = X.day != d; te = ~tr
    m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50,
                          objective="huber", alpha=300, verbose=-1)
    m.fit(X.loc[tr, F], X.loc[tr, "r"].clip(-1800, 1800))
    oof[te.values] = m.predict(X.loc[te, F])
X["new"] = X.pred + np.where(X.t_takeoff.notna(), oof, 0)     # only touch matched rows
ordm = X.y <= 7200
for nm, msk in [("all rows", X.y > 0), ("label<=2h", ordm), ("ADS-B matched", X.t_takeoff.notna() & ordm),
                ("not matched", X.t_takeoff.isna() & ordm)]:
    a = ((X.pred - X.y)[msk] ** 2).mean(); b = ((X.new - X.y)[msk] ** 2).mean()
    print(f"{nm:15s} n={msk.sum():5d} RMSE {np.sqrt(a):6.1f} -> {np.sqrt(b):6.1f}  MSE {(b / a - 1) * 100:+5.1f}%")
print("\nby month (label<=2h):")
for mo in sorted(X.day.str[:7].unique()):
    msk = ordm & X.day.str.startswith(mo); a = ((X.pred - X.y)[msk] ** 2).mean(); b = ((X.new - X.y)[msk] ** 2).mean()
    print(mo, f"{(b / a - 1) * 100:+.1f}%")
print("\nby airport (label<=2h):")
print(X[ordm].groupby("apt").apply(lambda g: pd.Series(dict(n=len(g), cov=g.t_takeoff.notna().mean(),
      dMSE=(((g.new - g.y) ** 2).mean() / ((g.pred - g.y) ** 2).mean() - 1) * 100))).round(2).to_string())

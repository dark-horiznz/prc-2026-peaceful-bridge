"""How much does a non-nested protocol flatter the later gates?  The same reduced system (soft gate, filed window, G4, G5) is scored on
every held-out month pair k twice; only the base estimates used to FIT the later gates differ:
  standard : base estimates of the other pairs j come from models trained without j (their training data include k)
  nested   : base estimates of the other pairs j come from models trained without j and without k
usage: python nested_gates.py <experiments dir> <pair index 0..5> <protocol> """
import glob, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
E, ki, proto = sys.argv[1], int(sys.argv[2]), sys.argv[3]
sys.path.insert(0, os.environ["PRC_CODE"] + "/final_2026_10_10/post")
import daily_layer as DL, day_diagnostics as DD
PW = os.environ["PRC_WORK"]; t0 = time.time()
A = pd.read_parquet(f"{E}/work/ablation/ablation_oof.parquet", columns=["MVT_ID", "y", "fold", "p_clf", "ordinary_branch"]).rename(columns={"p_clf": "p", "ordinary_branch": "n"})
k = sorted(set(A.fold))[ki]; A = A.set_index("MVT_ID")
if proto == "nested":
    for f in glob.glob(f"{E}/work/nested/pair_*.parquet"):
        a, b = os.path.basename(f)[5:-8].split("_")
        if k not in (a, b): continue
        q = pd.read_parquet(f); q = q[q.fold == (b if a == k else a)].set_index("MVT_ID"); A.loc[q.index, ["p", "n"]] = q[["p", "n"]].astype(A.p.dtype)
M = pd.read_parquet(f"{PW}/final/movements.parquet", columns=["MVT_ID", "PHASE", "split", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f", "FLIGHT_RULE", "AOBT_3_f", "EOBT_1_f"])
M = M[(M.PHASE == "DEP") & M.MVT_ID.isin(A.index)]
X = M.merge(A.reset_index(), on="MVT_ID"); sec = lambda c: (X.MVT_TIME_UTC - X[c]).dt.total_seconds()
X["d"], X["gL"], X["gA"], X["gE"] = sec("SCHED_TIME_UTC"), sec("LOBT_f"), sec("AOBT_3_f"), sec("EOBT_1_f")
lo, hi = np.maximum(X.gL - 3606, 0).to_numpy(), (X.gL + 3606).to_numpy(); fin = np.isfinite(lo)
def window(v): v = np.maximum(v, 0); v[fin] = np.clip(v[fin], lo[fin], hi[fin]); return v
X["before"] = window((X.p * X.d + (1 - X.p) * X.n).to_numpy(float)); te = (X.fold == k).to_numpy(); tr = ~te
K = DL.daily_targets(f"{PW}/pru/all_pre_departure_delays_2025.csv", X.ADEP.astype(str).unique())
# G4, error-variance weighted: variances from the training pairs
f = DL.frame(M, X.MVT_ID, X.before); f = f.set_index("MVT_ID").reindex(X.MVT_ID); lg = (X.d > 3600).to_numpy(); ap = X.ADEP.astype(str).to_numpy()
e2 = np.clip((X.y - X.before).to_numpy(), -3600, 3600) ** 2
var = pd.Series(e2[tr]).groupby([ap[tr], lg[tr]]).mean(); v = var.reindex(pd.MultiIndex.from_arrays([ap, lg])).to_numpy()
day = f.day.astype(str).str[:10].to_numpy(); ifr = f.ifr.fillna(False).to_numpy(bool); Kd = K.assign(day=K.day.astype(str).str[:10]).set_index(["apt", "day"]).K
w = np.where((X.d > 0) & ifr, v, 0.0); c = np.where(ifr, np.maximum(0, X.d - X.before), 0.0); g = pd.DataFrame({"a": ap, "day": day, "w": w, "c": c}).groupby(["a", "day"])[["w", "c"]].transform("sum")
gap = Kd.reindex(pd.MultiIndex.from_arrays([ap, day])).to_numpy() - g.c.to_numpy(); mv = np.where(np.isfinite(gap) & (g.w > 0), gap * w / np.maximum(g.w, 1e-9), 0.0)
X["after"] = window(X.before.to_numpy() - mv)
# G4, posterior: parameters fitted on the training pairs, applied to the scored pair
post = None
ff = f.reset_index(); ff["mo"] = X.MVT_TIME_UTC.dt.month.to_numpy(); ok = ff.pred.notna().to_numpy(); yv = X.y.to_numpy()
P = DL.fit(ff[tr & ok].reset_index(drop=True), X.y[tr & ok].reset_index(drop=True), K)
ms = sorted(ff.mo[tr].unique())[::3]; s = tr & ok & ff.mo.isin(ms).to_numpy(); a_ = ff[s].reset_index(drop=True)
_, Es = DL.apply(a_, K, P, B=None); Bl = DL.fit_loadings(a_, X.y[s].reset_index(drop=True), Es, P)
b_ = ff[te & ok].reset_index(drop=True); nw, _ = DL.apply(b_, K, P, B=Bl)
post = pd.Series(nw, index=b_.MVT_ID.to_numpy()).reindex(X.MVT_ID[te]).to_numpy(); post = np.where(np.isfinite(post), post, X.before[te])
# G5: residual correction on the variance-weighted estimate
X = X.merge(DD.diag(X, K), on="MVT_ID", how="left")
AB = ["ab_taxi_left", "ab_taxi_left_st", "ab_taxi_at_st", "ab_taxi_first", "ab_unc", "ab_unc_st"]
X = X.merge(pd.read_parquet(f"{PW}/final/evidence/adsb_features.parquet", columns=["MVT_ID"] + AB), on="MVT_ID", how="left")
X["hr"] = X.MVT_TIME_UTC.dt.hour + X.MVT_TIME_UTC.dt.minute / 60; X["apt"] = pd.Categorical(X.ADEP.astype(str)); X["dlt"] = X.after - X.before; X["an"] = X.after - X.n
for q in AB[:4]: X[q + "_ma"] = X[q] - X.after
FE = ["after", "before", "dlt", "d", "gA", "gL", "gE", "hr", "apt", "p", "n", "an", "dd_dn", "dd_res_before", "dd_res_after", "dd_res_after_pf", "dd_nlong", "dd_share"] + AB + [q + "_ma" for q in AB[:4]]
sh = (X.after <= 3000).to_numpy(); q = tr & sh
m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10, verbosity=-1, n_jobs=3, random_state=11)
m.fit(X.loc[q, FE], (X.y - X.after)[q].clip(-1800, 1800), categorical_feature=["apt"])
g5 = X.after.to_numpy(float).copy(); z = te & sh; g5[z] += m.predict(X.loc[z, FE]); g5 = window(g5)
os.makedirs(f"{E}/work/nested_gates", exist_ok=True)
pd.DataFrame({"MVT_ID": X.MVT_ID[te], "y": X.y[te], "before": X.before[te], "wls": X.after[te], "posterior": post, "g5": g5[te]}).to_parquet(f"{E}/work/nested_gates/{proto}_{k}.parquet", index=False)
r = lambda v: round(float(np.sqrt(np.mean((np.asarray(v) - X.y[te]) ** 2))), 3)
print(proto, k, "before", r(X.before[te]), "wls", r(X.after[te]), "posterior", r(post), "combined", r((post + X.after[te].to_numpy()) / 2), "g5", r(g5[te]), f"{time.time()-t0:.0f}s", flush=True)

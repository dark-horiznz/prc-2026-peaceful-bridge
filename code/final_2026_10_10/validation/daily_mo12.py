"""Month-out validation of the daily reconciliation layer (post/daily_layer.py) on 2025.
For each month m: priors (and ordinary-row loadings) fitted on the other eleven months' out-of-fold rows, the layer applied
to month m's out-of-fold prediction of the final pipeline (system F after the stacker), RMSE before / after.
usage: python daily_mo12.py <out.parquet> [months, default 1..12]"""
import sys, os, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "post"))
import daily_layer as DL

out = sys.argv[1]
PW = os.environ.get("PRC_WORK") or os.path.dirname(os.path.dirname(os.path.abspath(out)))   # <work root>/daily/<out>.parquet
months = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(1, 13))
P_ = pd.read_parquet(f"{PW}/F_val_prestack.parquet"); C = pd.read_parquet(f"{PW}/stack_jj/cv_oof.parquet"); V = P_.merge(C, on="MVT_ID")
pred = V.final.to_numpy(); mv = (V.apt != "LIRF").to_numpy() & (pred <= 3000)
s = pred.copy(); s[mv] = np.maximum(pred[mv] + 0.5 * V["corr"].to_numpy()[mv], 0); V["sys"] = s
if os.environ.get("PRC_TRAJ_CANDS"):   # trajectory patch as in production (post/apply_trajectory.py), month-pair held-out candidates
    import glob as _g
    Cd = pd.concat([pd.read_parquet(f) for f in _g.glob(os.environ["PRC_TRAJ_CANDS"])]).drop_duplicates("MVT_ID")
    Hh = pd.read_parquet(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "research_goal220_2026_10_07", "data", "frozen_validation",
                                      "F_heads.parquet"), columns=["MVT_ID", "p", "n", "override"])
    Z = V[["MVT_ID", "sys"]].merge(Hh, on="MVT_ID", how="left").merge(Cd[["MVT_ID", "candidate"]], on="MVT_ID", how="left")
    c, pp, nn = Z.candidate.to_numpy(), Z.p.to_numpy(), Z.n.to_numpy(); b = Z.sys.to_numpy()
    el = np.isfinite(c) & (pp <= 0.2) & (nn <= 3000) & (b <= 3000) & ~Z.override.fillna(True).astype(bool).to_numpy()
    b2 = b.copy(); b2[el] = np.maximum(b[el] + 0.3 * (1 - pp[el]) * np.clip(c[el] - nn[el], -900, 900), 0); V["sys"] = b2
    print(f"trajectory patch on {el.sum():,} 2025 rows", flush=True)
if os.environ.get("PRC_SYS_FILE"):   # second daily pass: start from a given 2025 prediction (e.g. after the meta-corrector)
    Sx = pd.read_parquet(os.environ["PRC_SYS_FILE"]).set_index("MVT_ID").sys
    V = V[V.MVT_ID.isin(Sx.index)].copy(); V["sys"] = Sx.reindex(V.MVT_ID).to_numpy()
M = pd.read_parquet(f"{PW}/final/movements.parquet", columns=["MVT_ID", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f", "FLIGHT_RULE", "AOBT_3_f"])
M = M[M.MVT_ID.isin(V.MVT_ID)]
f = DL.frame(M, V.MVT_ID, V.sys); f["y"] = V.set_index("MVT_ID").y.reindex(f.MVT_ID).to_numpy(); f["mo"] = pd.to_datetime(f.day).dt.month
T = DL.daily_targets(f"{PW}/pru/all_pre_departure_delays_2025.csv", f.apt.unique())
res = []
for m in months:
    t0 = time.time(); tr = f[f.mo != m]; te = f[f.mo == m].reset_index(drop=True)
    P = DL.fit(tr.drop(columns="y"), tr.y, T)
    new_long, Es = DL.apply(te.drop(columns="y"), T, P, B=None)
    # loadings: day updates on a sample of training months (other months only), then slopes
    trs = tr[tr.mo.isin([x for x in range(1, 13) if x != m][::3])].reset_index(drop=True)
    _, Es_tr = DL.apply(trs.drop(columns="y"), T, P, B=None)
    B = DL.fit_loadings(trs.drop(columns="y"), trs.y, Es_tr, P)
    new_all, Es_te = DL.apply(te.drop(columns="y"), T, P, B=B)
    u_te = Es_te - te.apt.map({a: P[a]["s_loc"] for a in P}).to_numpy()
    y = te.y.to_numpy(); r = lambda a: np.sqrt(np.mean((a - y) ** 2))
    rec = dict(month=m, before=r(te.pred.to_numpy()), long_only=r(new_long), with_ordinary=r(new_all), sec=round(time.time() - t0))
    for apt in sorted(te.apt.unique()):
        k = (te.apt == apt).to_numpy(); rec[apt] = np.sqrt(np.mean((new_all[k] - y[k]) ** 2)) - np.sqrt(np.mean((te.pred.to_numpy()[k] - y[k]) ** 2))
    res.append(rec); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    pd.DataFrame({"MVT_ID": te.MVT_ID, "y": y, "before": te.pred, "long_only": new_long, "after": new_all, "u": u_te}).to_parquet(out.replace(".parquet", f"_m{m}.parquet"), index=False)
pd.DataFrame(res).to_parquet(out, index=False)

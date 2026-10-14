"""Pilot: does ADS-B pushback add information on top of our out-of-fold taxi-out predictions?  (one day, labelled 2025 data)"""
import sys, numpy as np, pandas as pd, datetime as dt
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
DAY = sys.argv[1] if len(sys.argv) > 1 else "2025-01-15"
ADSB = sys.argv[2] if len(sys.argv) > 2 else "adsb_2025-01-15.parquet"

pts = pd.read_parquet(ADSB)
pts = pts[(pts.ts >= pd.Timestamp(DAY, tz="UTC").timestamp() - 3600) & (pts.ts < pd.Timestamp(DAY, tz="UTC").timestamp() + 86400 + 3600)]
print("points", len(pts), "aircraft", pts.hex.nunique())
gs = pts.gs.values; alt = pts.alt.values
pts["surf"] = (alt == -1) | ((alt <= 100) & (np.nan_to_num(gs, nan=99) < 40))

# ---- departures of the day (labelled), with our OOF predictions
A = pd.read_parquet("<scratch>")
dep = A[(A.PHASE == "DEP") & (A.split == "train") & (A.MVT_TIME_UTC.dt.strftime("%Y-%m-%d") == DAY)].copy()
dep["apt"] = dep.ADEP.astype(str)
dep["mvt_ts"] = (dep.MVT_TIME_UTC - pd.Timestamp("1970-01-01")).dt.total_seconds()
dep["blk_ts"] = (dep.BLOCK_TIME_UTC - pd.Timestamp("1970-01-01")).dt.total_seconds()
dep["y"] = dep.TAXITIME_SEC
V = pd.read_parquet("<project_root>/prc_taxi_v10_research/outputs/kaggle_v11/validation_oof.parquet")[["MVT_ID", "pred", "n", "p", "aobt_missing"]]
dep = dep.merge(V, on="MVT_ID", how="left")
print("departures", len(dep), "with OOF pred", dep.pred.notna().sum())
cs = lambda s: s.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
dep["cs_norm"] = cs(dep.FLIGHT.astype(object).fillna("")); dep["cs_nm"] = cs(dep.CALLSIGN_f.astype(object).fillna(""))

# ---- surface runs per aircraft/airport
GAP = 1200.0
runs = []
for (hexid, ap), g in pts.groupby(["hex", "airport"], sort=False):
    g = g.sort_values("ts")
    ts = g.ts.values; surf = g.surf.values; gsv = g.gs.values; lat = g.lat.values; lon = g.lon.values; csg = g.callsign.values
    n = len(g); i = 0
    while i < n:
        if not surf[i]:
            i += 1; continue
        j = i + 1
        while j < n and surf[j] and ts[j] - ts[j - 1] <= GAP:
            j += 1
        # takeoff: next sample airborne within 120 s with speed, or last surface sample already fast
        to = False
        if j < n and (not surf[j]) and ts[j] - ts[j - 1] <= 120 and (np.isnan(gsv[j]) or gsv[j] >= 40):
            to = True
        if gsv[j - 1] >= 40:
            to = True
        if to:
            cs_run = next((c for c in csg[i:j][::-1] if isinstance(c, str) and c), None)
            runs.append(dict(hex=hexid, ap=ap, i0=i, j0=j, ts=ts[i:j], gs=gsv[i:j], lat=lat[i:j], lon=lon[i:j],
                             t_end=ts[j - 1], cs=(None if cs_run is None else "".join(ch for ch in cs_run.upper() if ch.isalnum()))))
        i = j
print("departure-like surface runs:", len(runs))
R = pd.DataFrame([{k: v for k, v in r.items() if k not in ("ts", "gs", "lat", "lon")} for r in runs])
print(R.groupby("ap").size().to_dict())

# ---- greedy 1:1 matching by takeoff time (+-180 s); callsign match preferred
pairs = []
for ap, d in dep.groupby("apt"):
    rr = R[R.ap == ap]
    if rr.empty: continue
    te = rr.t_end.values; idx = rr.index.values
    for k, row in d.iterrows():
        lo = np.searchsorted(np.sort(te), row.mvt_ts - 180);
    # simpler: brute force with sorted arrays
    order = np.argsort(te); te_s = te[order]; idx_s = idx[order]
    for k, row in d.iterrows():
        a, b = np.searchsorted(te_s, [row.mvt_ts - 180, row.mvt_ts + 180])
        for q in range(a, b):
            ri = idx_s[q]
            csm = (R.at[ri, "cs"] is not None) and (R.at[ri, "cs"] in (row.cs_norm, row.cs_nm))
            pairs.append((not csm, abs(te_s[q] - row.mvt_ts), k, ri))
pairs.sort(key=lambda t: (t[0], t[1]))
used_d, used_r, match = set(), set(), {}
for nocs, dt_, k, ri in pairs:
    if k in used_d or ri in used_r: continue
    used_d.add(k); used_r.add(ri); match[k] = (ri, nocs, dt_)
print("matched departures:", len(match), "of", len(dep))

rows = []
for k, (ri, nocs, dt_) in match.items():
    r = runs[ri]; ts, g, la, lo = r["ts"], r["gs"], r["lat"], r["lon"]
    g = np.where(np.isnan(g), 99, g)
    stationary_first = g[0] <= 1.5
    # first sample where speed exceeds 2.5 kt after a stationary prefix
    mv = np.flatnonzero(g > 2.5)
    t_move = ts[mv[0]] if len(mv) else np.nan
    # last stationary sample time (before first movement)
    stat = np.flatnonzero(g[: (mv[0] if len(mv) else len(g))] <= 1.5)
    t_laststat = ts[stat[-1]] if len(stat) else np.nan
    rows.append(dict(idx=k, nocs=nocs, t_end=r["t_end"], t_first=ts[0], gs_first=g[0], n_pts=len(ts), t_move=t_move, t_laststat=t_laststat,
                     stationary_first=stationary_first, dur=ts[-1] - ts[0],
                     d_first_moved=float(np.hypot((la[0] - la[min(len(la)-1, 5)]) * 111e3, (lo[0] - lo[min(len(lo)-1, 5)]) * 75e3))))
M = pd.DataFrame(rows).set_index("idx")
D = dep.join(M, how="inner")
D["adsb_taxi_first"] = D.mvt_ts - D.t_first
D["adsb_taxi_move"] = D.mvt_ts - D.t_move
D["adsb_taxi_laststat"] = D.mvt_ts - D.t_laststat
D["cov_stat"] = D.stationary_first & D.t_move.notna()
print("\ncoverage per airport (matched; with stationary-start=usable pushback)")
cov = dep.groupby("apt").size().to_frame("dep").join(D.groupby("apt").size().rename("matched")).join(D[D.cov_stat].groupby("apt").size().rename("usable")).fillna(0)
cov["matched%"] = (cov.matched / cov.dep * 100).round(1); cov["usable%"] = (cov.usable / cov.dep * 100).round(1)
print(cov)

U = D[D.cov_stat & D.y.between(60, 7200)].copy()
print("\nusable rows:", len(U))
for c in ["adsb_taxi_move", "adsb_taxi_laststat", "adsb_taxi_first"]:
    e = (U[c] - U.y)
    print(f"{c:20s}: median err {e.median():7.1f}  IQR [{e.quantile(.25):7.1f},{e.quantile(.75):7.1f}]  RMSE {np.sqrt((e**2).mean()):7.1f}  within60s {np.mean(e.abs() <= 60):.2f}  within300s {np.mean(e.abs() <= 300):.2f}")
if U.pred.notna().any():
    UU = U[U.pred.notna()].copy()
    print("\nour OOF pred on these rows: RMSE", round(np.sqrt(((UU.pred - UU.y) ** 2).mean()), 1), " | NM proxy-based normal-branch n:", round(np.sqrt(((UU.n - UU.y) ** 2).mean()), 1))
    # per-airport results
    print(UU.groupby("apt").apply(lambda g: pd.Series(dict(n=len(g), rmse_pred=np.sqrt(((g.pred - g.y) ** 2).mean()),
          rmse_adsb_move=np.sqrt(((g.adsb_taxi_move - g.y) ** 2).mean()), med_bias_move=(g.adsb_taxi_move - g.y).median()))).round(1))
    # cross-validated linear blend: y ~ a*pred + b*adsb_move + c (per-airport intercept via median bias removal)
    from sklearn.model_selection import KFold
    from sklearn.linear_model import Ridge
    X = UU[["pred", "adsb_taxi_move"]].values; yv = UU.y.values
    oof = np.zeros(len(UU)); oof_b = np.zeros(len(UU))
    kf = KFold(5, shuffle=True, random_state=0)
    for tr, te in kf.split(X):
        # airport-wise bias of the adsb estimate relative to pred residual
        m = Ridge(alpha=1.0).fit(X[tr], yv[tr]); oof[te] = m.predict(X[te])
    print("CV blend  RMSE:", round(np.sqrt(((oof - yv) ** 2).mean()), 1), "  vs pred alone:", round(np.sqrt(((UU.pred - UU.y) ** 2).mean()), 1),
          " | MSE reduction on covered rows: %.1f%%" % (100 * (1 - ((oof - yv) ** 2).mean() / ((UU.pred - UU.y) ** 2).mean())))
    UU.to_parquet("pilot_usable_rows.parquet")
D.to_parquet("pilot_matched.parquet")

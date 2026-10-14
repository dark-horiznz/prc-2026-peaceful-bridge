"""Score ADS-B off-block evidence against labelled 2025 departures and our out-of-fold predictions.

usage: python eval_days.py <adsb_dir> [day ...]      (default: every labelled day with an extract in adsb_dir)
writes <adsb_dir>/features_labelled.parquet (one row per departure, ADS-B evidence + label + OOF prediction)
"""
import glob, os, sys
import numpy as np
import pandas as pd
import adsb_match as m

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
CACHE = "<scratch>"
OOF = "<project_root>/prc_taxi_v10_research/outputs/kaggle_v11/validation_oof.parquet"

adsb_dir = sys.argv[1]
days = sys.argv[2:] or sorted(os.path.basename(f)[5:15] for f in glob.glob(os.path.join(adsb_dir, "adsb_2025-*.parquet")))
A = pd.read_parquet(CACHE)
dep_all = A[(A.PHASE == "DEP") & (A.split == "train")]
dep_all = dep_all.assign(day=dep_all.MVT_TIME_UTC.dt.strftime("%Y-%m-%d"))
V = pd.read_parquet(OOF)[["MVT_ID", "pred"]]

parts = []
for day in days:
    d = dep_all[dep_all.day == day]
    if d.empty:
        continue
    F = m.day_features(day, d, adsb_dir)
    if F is None:
        continue
    F = F.join(d[["ADEP", "TAXITIME_SEC", "AOBT_3_f", "SCHED_TIME_UTC"]]).assign(day=day)
    parts.append(F)
    print(day, "departures", len(d), "matched", int(F.t_takeoff.notna().sum()), flush=True)
X = pd.concat(parts).merge(V, on="MVT_ID", how="left")
X["y"] = X.TAXITIME_SEC; X["apt"] = X.ADEP.astype(str)
X.to_parquet(os.path.join(adsb_dir, "features_labelled.parquet"))

ok = X.y.between(60, 7200)
print(f"\n{len(X)} departures, labels 60..7200 s: {ok.sum()}, with OOF pred: {X.pred.notna().sum()}")
print("matched share by airport:")
print((X.groupby("apt").t_takeoff.apply(lambda s: s.notna().mean()) * 100).round(1).to_string())
print("\nstand_src (matched):", X.stand_src.value_counts().to_dict())

Z = X[ok & X.t_takeoff.notna()].copy()
Z["long"] = Z.rest_dur >= m.PARK_LONG
Z["unc"] = Z.t_left - Z.t_at_stand
rows = []
for est in ["taxi_at_stand", "taxi_left", "taxi_first"]:
    for (src, lng), g in Z.groupby(["stand_src", "long"], dropna=False):
        e = (g[est] - g.y).dropna()
        if len(e) < 20:
            continue
        rows.append(dict(est=est, src=src, long=lng, n=len(e), med=e.median(), mad=(e - e.median()).abs().median(),
                         w60=(e.sub(e.median()).abs() <= 60).mean(), w180=(e.sub(e.median()).abs() <= 180).mean()))
print("\nestimator error (estimate - label), by evidence type:")
print(pd.DataFrame(rows).round(2).to_string(index=False))

# low-uncertainty stand departures: error by airport
G = Z[Z.stand_src.isin(["inbound", "static"]) & (Z.unc <= 120)]
print(f"\nstand departures with t_left - t_at <= 120 s: {len(G)} ({len(G) / ok.sum() * 100:.1f}% of labelled rows)")
print(G.groupby("apt").apply(lambda g: pd.Series(dict(n=len(g), med=(g.taxi_left - g.y).median(),
      w60=((g.taxi_left - g.y - (g.taxi_left - g.y).median()).abs() <= 60).mean()))).round(2).to_string())

# inbound turnaround bound: is label <= turn_min (taxi cannot start before the aircraft parked)?
T = Z[Z.turn_min.notna()]
print(f"\nturn bound available: {len(T)}; label <= turn_min in {(T.y <= T.turn_min + 60).mean():.3f}")

# gated blend vs our OOF prediction (cross-validated by day)
P = Z[Z.pred.notna() & Z.taxi_left.notna() & Z.stand_src.isin(["inbound", "static"])].copy()
if len(P) > 50:
    P["lag"] = P.groupby("apt").apply(lambda g: (g.taxi_left - g.y).median()).reindex(P.apt).values  # in-sample lag, refined later
    oof = P.pred.copy()
    for dday in P.day.unique():
        tr = P[P.day != dday]; te = P.day == dday
        lag = tr.groupby("apt").apply(lambda g: (g.taxi_left - g.y).median())
        est = P.loc[te, "taxi_left"] - P.loc[te, "apt"].map(lag).fillna(0)
        gate = ((est - P.loc[te, "pred"]).abs() <= 600) & (P.loc[te, "unc"] <= 300)
        oof[te] = np.where(gate, 0.5 * est + 0.5 * P.loc[te, "pred"], P.loc[te, "pred"])
    if P.day.nunique() > 1:
        b = ((P.pred - P.y) ** 2).mean(); a = ((oof - P.y) ** 2).mean()
        print(f"\nleave-one-day-out gated 50/50 blend on {len(P)} stand rows: RMSE {np.sqrt(b):.1f} -> {np.sqrt(a):.1f} ({(1 - a / b) * 100:.1f}% MSE)")

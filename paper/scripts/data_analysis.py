"""E4: properties of the 2025 records used in the paper. Writes out/data_facts.json and small CSV tables for the figures.
usage: python data_analysis.py <out dir>"""
import os
import json, sys, numpy as np, pandas as pd

out = sys.argv[1]
PW = os.environ["PRC_WORK"]
M = pd.read_parquet(f"{PW}/final/movements.parquet")
M = M[M.split == "train"]
D = M[M.PHASE == "DEP"].copy()
D["y"] = D.TAXITIME_SEC.astype(float)
D["d"] = (D.MVT_TIME_UTC - D.SCHED_TIME_UTC).dt.total_seconds()
D["mo"] = D.MVT_TIME_UTC.dt.month
D["apt"] = D.ADEP.astype(str)
F = {}
F["movements_2025"] = int(len(M))
F["departures"] = int(len(D))
F["median_y"] = float(D.y.median()); F["p95_y"] = float(D.y.quantile(0.95)); F["p99_y"] = float(D.y.quantile(0.99)); F["max_y"] = float(D.y.max())
F["over_2h"] = int((D.y > 7200).sum())
F["negative_y"] = int((D.y < 0).sum())
med = D.groupby(["apt", "mo"]).y.transform("median")
se = (D.y - med) ** 2
F["share_sqdev_over_2h"] = float(se[D.y > 7200].sum() / se.sum())
srt = np.sort(se.to_numpy())[::-1]
F["share_sqdev_top"] = {str(k): float(srt[:k].sum() / srt.sum()) for k in [100, 208, 1000, 2085]}
pd.DataFrame({"frac": np.arange(1, len(srt) + 1)[::200] / len(srt), "share": (np.cumsum(srt) / srt.sum())[::200]}).to_csv(f"{out}/concentration.csv", index=False)
a = D.assign(se=se).groupby("apt").agg(n=("y", "size"), median=("y", "median"), p90=("y", lambda s: s.quantile(.9)), p99=("y", lambda s: s.quantile(.99)),
                                       q10=("y", lambda s: s.quantile(.1)), q25=("y", lambda s: s.quantile(.25)), q75=("y", lambda s: s.quantile(.75)),
                                       se=("se", "sum"), nm_missing=("LOBT_f", lambda s: s.isna().mean()))
a["se_share"] = a.se / a.se.sum(); a["n_share"] = a.n / a.n.sum()
a.drop(columns="se").to_csv(f"{out}/airports.csv")

# schedule-copy signature: among departures leaving more than an hour after schedule, label within tol of take-off minus schedule
late = D[D.d > 3600]
tol = [0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 30, 60, 120, 300]
rows = []
for apt, g in late.groupby("apt"):
    for t in tol:
        rows.append((apt, t, len(g), int(((g.y - g.d).abs() <= t).sum())))
pd.DataFrame(rows, columns=["apt", "tol", "late", "match"]).to_csv(f"{out}/copy_tolerance.csv", index=False)
F["late_departures"] = int(len(late))
# comparison population: same match window shifted by 10 min (chance agreement)
F["shifted_window"] = {apt: float((((g.y - (g.d - 600)).abs() <= 10)).mean()) for apt, g in late.groupby("apt")}
F["copy_10s"] = {apt: [int(((g.y - g.d).abs() <= 10).sum()), int(len(g))] for apt, g in late.groupby("apt")}
lm = late[late.apt == "LIRF"]
lm = lm.assign(c=(lm.y - lm.d).abs() <= 10)
lm.groupby("mo").c.agg(["mean", "sum", "size"]).to_csv(f"{out}/copy_rome_month.csv")
rome_copy = (D.apt == "LIRF") & (D.d > 3600) & ((D.y - D.d).abs() <= 10)
F["rome_copy_n"] = int(rome_copy.sum()); F["rome_copy_share_sqdev"] = float(se[rome_copy].sum() / se.sum())
F["rome_sqdev_share"] = float(a.se_share["LIRF"]); F["rome_flight_share"] = float(a.n_share["LIRF"])
# date shifts
F["y_near_24h"] = int(((D.y > 84000) & (D.y < 92000)).sum())

# NM join window
has = D.LOBT_f.notna()
gapL = (D.BLOCK_TIME_UTC - D.LOBT_f).dt.total_seconds()
F["nm_matched_share"] = float(has.mean())
F["nm_window_max_abs"] = float(gapL[has].abs().max())
F["nm_window_within_3606"] = float((gapL[has].abs() <= 3606).mean())
h, edges = np.histogram(gapL[has].clip(-4500, 4500), bins=np.arange(-4500, 4501, 100))
pd.DataFrame({"left": edges[:-1], "n": h}).to_csv(f"{out}/lobt_gap_hist.csv", index=False)

# daily total identity
E = pd.read_csv(f"{PW}/pru/all_pre_departure_delays_2025.csv")
E = E[E.APT_ICAO.isin(D.apt.unique())]
E = E.assign(day=E.FLT_DATE.astype(str).str[:10], K=E.DLY_ALL_PRE_2 * 60.0).rename(columns={"APT_ICAO": "apt"})[["apt", "day", "K", "FLT_DEP_IFR_2"]]
D["day"] = D.MVT_TIME_UTC.dt.strftime("%Y-%m-%d")
D["c"] = np.maximum(0, D.d - D.y)
g = D.groupby(["apt", "day"]).agg(lab=("c", "sum"), n=("c", "size"), d_only=("d", lambda s: np.maximum(0, s).sum())).reset_index()
j = g.merge(E, on=["apt", "day"])
F["day_n"] = int(len(j))
F["day_corr"] = float(np.corrcoef(j.lab, j.K)[0, 1])
F["day_corr_schedule_only"] = float(np.corrcoef(j.d_only, j.K)[0, 1])
F["day_median_ratio"] = float(np.median(j.K[j.lab > 0] / j.lab[j.lab > 0]))
err = (j.K - j.lab) / j.n
F["day_abs_err_per_dep_median"] = float(err.abs().median()); F["day_abs_err_per_dep_p95"] = float(err.abs().quantile(0.95))
F["day_count_exact"] = float((j.n == j.FLT_DEP_IFR_2).mean())
j[["apt", "day", "lab", "K", "n"]].to_csv(f"{out}/daily_identity.csv", index=False)

# ADS-B coverage by airport and month (training year from the feature table of the final run)
A = pd.read_parquet(f"{PW}/final/evidence/adsb_features.parquet", columns=["MVT_ID", "ab_matched"])
dep_all = M[M.PHASE == "DEP"]
allm = pd.read_parquet(f"{PW}/final/movements.parquet", columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "split"])
allm = allm[allm.PHASE == "DEP"].merge(A, on="MVT_ID", how="left")
allm["ym"] = allm.MVT_TIME_UTC.dt.strftime("%Y-%m")
cov = allm.groupby(["ADEP", "ym"], observed=True).ab_matched.apply(lambda s: s.fillna(0).mean()).reset_index()
cov.to_csv(f"{out}/adsb_coverage.csv", index=False)
json.dump(F, open(f"{out}/data_facts.json", "w"), indent=1)
print(json.dumps(F, indent=1))

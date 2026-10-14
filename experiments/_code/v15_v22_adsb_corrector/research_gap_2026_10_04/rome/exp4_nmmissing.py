"""Exp 4: signal inventory on Rome NM-missing rows (copy vs not). Univariate AUC (month-pair CV not needed for univariate) and shallow-model gain."""
import numpy as np, pandas as pd, glob, re
from sklearn.metrics import roc_auc_score
RAW = "<scratch>"
tr = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(RAW + "training_2025-*.parquet"))], ignore_index=True)
L = tr[(tr.PHASE_mvt == "DEP") & (tr.ADEP_mvt == "LIRF")].copy().reset_index(drop=True)
L["g"] = (L.MVT_TIME_UTC_mvt - L.SCHED_TIME_UTC_mvt).dt.total_seconds()
L["y"] = L.TAXITIME_SEC_mvt; L["bs"] = (L.BLOCK_TIME_UTC_mvt - L.SCHED_TIME_UTC_mvt).dt.total_seconds()
L["cp"] = (L.bs.abs() <= 6).astype(int)
L["nm"] = L.AOBT_3_flt.notna().astype(int)
L["F"] = L.FLIGHT_mvt.fillna("NA").astype(str)
grp = L.groupby("F").nm.agg(["sum", "count"]); L["rF"] = (L.F.map(grp["sum"]) - L.nm + .9 * 3) / (L.F.map(grp["count"]) - 1 + 3)
loc = L.SCHED_TIME_UTC_mvt.dt.tz_convert("Europe/Rome")
L["sched_hour"] = loc.dt.hour + loc.dt.minute / 60
tl = L.MVT_TIME_UTC_mvt.dt.tz_convert("Europe/Rome"); L["T_hour"] = tl.dt.hour + tl.dt.minute / 60
L["dow"] = loc.dt.dayofweek; L["month"] = loc.dt.month
L["Tsec0"] = (L.MVT_TIME_UTC_mvt.dt.second == 0).astype(int)
L["flen"] = L.F.str.len(); L["dupcs"] = L.F.map(lambda s: int(bool(re.match(r"^([A-Z]{3})([A-Z]{1,2})(\d+[A-Z]*)$", s)) and (s[:3].endswith(s[3:5]) or s[3:5] in s[:3])))
L["ades1"] = L.ADES_mvt.fillna("?").str[0]; L["ades2"] = L.ADES_mvt.fillna("??").str[:2]
L["stand_n"] = pd.to_numeric(L.STAND_mvt.astype(str).str.extract(r"(\d+)")[0], errors="coerce")
L["rwy25"] = L.RUNWAY_mvt.astype(str).str.startswith("25").astype(int)
L["wide"] = L.AIRCRAFT_TYPE_mvt.astype(str).str[:2].isin(["B7", "A3", "B3"]).astype(int)
L["ismonth_start"] = (L.MVT_TIME_UTC_mvt.dt.day <= 2).astype(int)
M = L[(L.nm == 0) & (L.g > 3600) & (L.y < 85000)].copy()
print("NM-missing, gap>3600, non-shift rows:", len(M), " copy rate %.3f" % M.cp.mean())
for c in ["g", "rF", "sched_hour", "T_hour", "dow", "month", "Tsec0", "flen", "dupcs", "stand_n", "rwy25", "wide", "ismonth_start"]:
    d = M[[c, "cp"]].dropna()
    print(f"{c:14s} AUC {roc_auc_score(d.cp, d[c]):.3f}  (n={len(d)})")
for c in ["ades1", "ades2"]:
    t = M.groupby(c).cp.agg(["size", "mean"]); t = t[t["size"] >= 25].sort_values("mean")
    print("\n", c, t.round(2).T.to_string())
print("\nhour-of-day (Rome local, SCHED) copy rate among NM-missing gap>3600:")
print(M.groupby(M.sched_hour.astype(int)).cp.agg(["size", "mean"]).round(2).T.to_string())

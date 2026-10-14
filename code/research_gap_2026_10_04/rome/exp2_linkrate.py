"""Exp 2: does the flight-level NM link rate separate copy / normal among NM-missing Rome rows?
Hypothesis: two reasons for 'no NM record': (M1) the flight designator never matches NM (identity), (M2) timing window failed.
Under M1 the missing flag carries no timing information; under M2 it does."""
import numpy as np, pandas as pd, glob
RAW = "<scratch>"
tr = pd.concat([pd.read_parquet(f, columns=["MVT_ID_mvt", "FLIGHT_mvt", "ADEP_mvt", "PHASE_mvt", "MVT_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt",
      "BLOCK_TIME_UTC_mvt", "TAXITIME_SEC_mvt", "AOBT_3_flt"]) for f in sorted(glob.glob(RAW + "training_2025-*.parquet"))], ignore_index=True)
L = tr[(tr.PHASE_mvt == "DEP") & (tr.ADEP_mvt == "LIRF")].copy().reset_index(drop=True)
L["g"] = (L.MVT_TIME_UTC_mvt - L.SCHED_TIME_UTC_mvt).dt.total_seconds()
L["y"] = L.TAXITIME_SEC_mvt
L["bs"] = (L.BLOCK_TIME_UTC_mvt - L.SCHED_TIME_UTC_mvt).dt.total_seconds()
L["nm"] = L.AOBT_3_flt.notna().astype(int)
L["F"] = L.FLIGHT_mvt.fillna("NA").astype(str)
grp = L.groupby("F").nm.agg(["sum", "count"])
L["r_sum"] = L.F.map(grp["sum"]) - L.nm; L["r_cnt"] = L.F.map(grp["count"]) - 1
L["rF"] = (L.r_sum + 0.5) / (L.r_cnt + 1)           # smoothed leave-one-out NM link rate of the flight designator
L["cls"] = np.where(L.bs.abs() <= 6, "copy", np.where((L.y > 85000) & (L.y < 89500), "shift", np.where(L.y <= 3600, "normal", "other")))
M = L[(L.nm == 0)]
print("NM-missing LIRF rows:", len(M))
for lo, hi in [(0, 3600), (3600, 7200), (7200, 10000), (10000, 14400), (14400, 25000), (25000, 1e9)]:
    s = M[(M.g > lo) & (M.g <= hi)]
    if len(s) == 0: continue
    t = pd.crosstab(pd.cut(s.rF, [0, .3, .6, .9, 1.0]), s.cls)
    t["n"] = t.sum(axis=1); t["copy%"] = (100 * t.get("copy", 0) / t.n).round(0)
    print(f"\n-- gap {lo}-{hi}: rows {len(s)}"); print(t.to_string())
print("\nshare of NM-missing rows whose flight designator has no other NM-present row (r_cnt>=3 & r_sum==0): %.3f" % (((M.r_cnt >= 3) & (M.r_sum == 0)).mean()))

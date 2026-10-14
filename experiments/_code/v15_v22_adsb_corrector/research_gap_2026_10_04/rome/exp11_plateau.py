"""Exp 11: does the NM default-taxi plateau (AOBT_3 = takeoff - ~842 s at Rome) mark rows where the airport also lacked a real off-block (copy)?"""
import numpy as np, pandas as pd, glob
RAW = "<scratch>"
tr = pd.concat([pd.read_parquet(f, columns=["MVT_ID_mvt", "FLIGHT_mvt", "ADEP_mvt", "PHASE_mvt", "MVT_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt", "BLOCK_TIME_UTC_mvt", "TAXITIME_SEC_mvt", "AOBT_3_flt", "LOBT_flt"]) for f in sorted(glob.glob(RAW + "training_2025-*.parquet"))], ignore_index=True)
L = tr[(tr.PHASE_mvt == "DEP") & (tr.ADEP_mvt == "LIRF") & tr.AOBT_3_flt.notna()].copy().reset_index(drop=True)
L["g"] = (L.MVT_TIME_UTC_mvt - L.SCHED_TIME_UTC_mvt).dt.total_seconds(); L["y"] = L.TAXITIME_SEC_mvt
L["cp"] = ((L.BLOCK_TIME_UTC_mvt - L.SCHED_TIME_UTC_mvt).abs() <= pd.Timedelta("6s")).astype(int)
L["ta"] = (L.MVT_TIME_UTC_mvt - L.AOBT_3_flt).dt.total_seconds()
# the default-taxi plateau: histogram of ta
h = L.ta.round().astype(int).value_counts().sort_index()
print("ta (T - AOBT_3) density around 700..1000 (rows per second):")
print(h.loc[700:1000].rolling(10).mean().dropna().iloc[::20].round(1).to_dict())
for half in [4, 8, 12]:
    L["plat"] = ((L.ta - 842).abs() <= half).astype(int)
    d = L[L.g > 1800]
    print("half-width %d: plateau share %.3f; among delayed (g>1800): P(copy|plateau)=%.3f (n=%d) vs P(copy|not)=%.3f (n=%d)" % (
        half, L.plat.mean(), d[d.plat == 1].cp.mean(), (d.plat == 1).sum(), d[d.plat == 0].cp.mean(), (d.plat == 0).sum()))
L["plat"] = ((L.ta - 842).abs() <= 8).astype(int)
d = L[L.g > 3600]
print("\nby gap band (g>1800), P(copy): plateau / non-plateau")
print(d.groupby([pd.cut(d.g, [1800, 3600, 7200, 14400, 1e9]), "plat"], observed=True).cp.agg(["size", "mean"]).round(3).unstack().to_string())
print("\nmean label for plateau rows vs T-AOBT_3 (copy rows): ", L[(L.plat == 1) & (L.cp == 1) & (L.g > 3600)].y.describe().round(0).to_dict())
print("AOBT_3 - SCHED for copy rows (delayed) plateau vs not:")
d["a_s"] = (d.AOBT_3_flt - d.SCHED_TIME_UTC_mvt).dt.total_seconds()
print(d.groupby(["plat", "cp"]).a_s.describe().round(0).to_string())

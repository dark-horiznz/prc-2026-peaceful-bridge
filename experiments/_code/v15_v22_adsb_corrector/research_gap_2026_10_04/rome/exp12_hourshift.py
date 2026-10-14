"""Exp 12: hour-multiple offsets (label - NM proxy ~ +-3600 k) at Rome: who, when?"""
import numpy as np, pandas as pd, glob
RAW = "<scratch>"
tr = pd.concat([pd.read_parquet(f, columns=["MVT_ID_mvt", "FLIGHT_mvt", "ADEP_mvt", "PHASE_mvt", "MVT_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt", "BLOCK_TIME_UTC_mvt", "TAXITIME_SEC_mvt", "AOBT_3_flt", "LOBT_flt"]) for f in sorted(glob.glob(RAW + "training_2025-*.parquet"))], ignore_index=True)
for apt in ["LIRF", "EGLL"]:
    L = tr[(tr.PHASE_mvt == "DEP") & (tr.ADEP_mvt == apt) & tr.AOBT_3_flt.notna()].copy().reset_index(drop=True)
    L["g"] = (L.MVT_TIME_UTC_mvt - L.SCHED_TIME_UTC_mvt).dt.total_seconds(); L["y"] = L.TAXITIME_SEC_mvt
    L["d"] = L.y - ((L.MVT_TIME_UTC_mvt - L.AOBT_3_flt).dt.total_seconds() - 51)
    L["cp"] = ((L.BLOCK_TIME_UTC_mvt - L.SCHED_TIME_UTC_mvt).abs() <= pd.Timedelta("6s"))
    for k in [-7200, -3600, 3600, 7200]:
        s = L[((L.d - k).abs() <= 300) & ~L.cp]
        base = L[((L.d - k - 1500).abs() <= 300) | ((L.d - k + 1500).abs() <= 300)]
        print(apt, "offset", k, "rows", len(s), "(neighbour-bin avg %.0f)" % (len(base) / 2))
    s = L[((L.d - 3600).abs() <= 300) & ~L.cp | ((L.d - 7200).abs() <= 300) & ~L.cp]
    s = s.assign(m=s.MVT_TIME_UTC_mvt.dt.month, air=s.FLIGHT_mvt.astype(str).str[:3], day=s.MVT_TIME_UTC_mvt.dt.date)
    print(apt, "rows with +1h/+2h offset:", len(s))
    print(" by month:", s.m.value_counts().sort_index().to_dict())
    print(" by airline:", s.air.value_counts().head(12).to_dict())
    print(" top days:", s.day.value_counts().head(8).to_dict())
    print(" copy-excluded; typical y:", s.y.describe().round(0).to_dict())

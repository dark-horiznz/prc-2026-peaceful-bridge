import numpy as np, pandas as pd
A = pd.read_parquet("<scratch>", columns=["MVT_ID", "PHASE", "ADEP", "ADES", "FLIGHT", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f", "AOBT_3_f", "split", "TAXITIME_SEC", "BLOCK_TIME_UTC"])
APT = {"EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"}
dep = A[(A.PHASE == "DEP")]; arr = A[A.PHASE == "ARR"]
nm = dep[dep.LOBT_f.isna() & (dep.ADEP.astype(str) == "LIRF") & dep.ADES.astype(str).isin(APT)]
cand = arr[["FLIGHT", "ADEP", "ADES", "MVT_TIME_UTC", "LOBT_f", "AOBT_3_f"]].rename(columns={"MVT_TIME_UTC": "T_arr", "LOBT_f": "LOBT_a", "AOBT_3_f": "AOBT_a"})
m = nm.merge(cand, on=["FLIGHT", "ADEP", "ADES"], how="inner")
m["dt"] = (m.T_arr - m.MVT_TIME_UTC).dt.total_seconds()
m = m[(m.dt > 0) & (m.dt < 6 * 3600)].sort_values("dt").drop_duplicates("MVT_ID")
m = m[m.LOBT_a.notna() & m.AOBT_a.notna()].copy()
m["gL"] = (m.MVT_TIME_UTC - m.LOBT_a).dt.total_seconds(); m["gA"] = (m.MVT_TIME_UTC - m.AOBT_a).dt.total_seconds()
m["gS"] = (m.MVT_TIME_UTC - m.SCHED_TIME_UTC).dt.total_seconds()
m["cp"] = ((m.BLOCK_TIME_UTC - m.SCHED_TIME_UTC).dt.total_seconds().abs() <= 6)
r = m[((m.gS - m.gL).abs() <= 3606) & (m.gS >= 4400)]
print("rule rows by split:", r.split.value_counts().to_dict())
t = r[r.split == "train"]
print("2025: gA range", t.gA.describe().round(0).to_dict()); print("labels", t.TAXITIME_SEC.describe().round(0).to_dict(), "copies", t.cp.sum())
print("2025 rows with gA>3600:", (t.gA > 3600).sum())
k = r[r.split == "rank"][["MVT_ID", "FLIGHT", "gS", "gL", "gA"]].sort_values("gA"); print(k.round(0).to_string())
# all 2025 LIRF no-NM departures (no gS condition) with arrival-side NM and gA > 3600: what labels?
w = m[(m.split == "train") & (m.gA > 3600)]
print("2025 no-NM LIRF deps with arrival NM and gA>3600:", len(w)); print(w[["FLIGHT", "gS", "gL", "gA", "TAXITIME_SEC", "cp"]].round(0).head(30).to_string())

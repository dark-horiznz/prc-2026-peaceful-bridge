"""Post-step for any submission: Rome departures with no NM record whose arrival row carries the NM record.

Logic (all from 2025 data): the NM record is joined to a departure only if BLOCK is within LOBT +-3606 s.  When the
departure has no NM record but the same flight's arrival row (destination among the 10 airports) does, the departure's
BLOCK was outside that window (97.5% of 906 such 2025 departures).  If SCHED lies inside the window, BLOCK = SCHED (a
schedule copy) is impossible.  At LIRF, for such departures delayed more than 4,400 s, 2025 has 69 cases, 0 copies,
labels <= 1,800 s, label - (T - AOBT_3 - 51) mean +112 s.  Our base predicts a copy mixture there.
Rule: prediction = T - AOBT_3(arrival row) - 51 + 112.
usage: python post_lirf_arrival.py <in.parquet> <out.parquet>
"""
import sys
import numpy as np, pandas as pd

inp, outp = sys.argv[1:3]
CACHE = "<scratch>"
APT = {"EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"}
OFFSET = 112.0
A = pd.read_parquet(CACHE, columns=["MVT_ID", "PHASE", "ADEP", "ADES", "FLIGHT", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f", "AOBT_3_f", "split"])
dep = A[(A.PHASE == "DEP") & (A.split == "rank")]; arr = A[A.PHASE == "ARR"]
nm = dep[dep.LOBT_f.isna() & (dep.ADEP.astype(str) == "LIRF") & dep.ADES.astype(str).isin(APT)]
cand = arr[["FLIGHT", "ADEP", "ADES", "MVT_TIME_UTC", "LOBT_f", "AOBT_3_f"]].rename(columns={"MVT_TIME_UTC": "T_arr", "LOBT_f": "LOBT_a", "AOBT_3_f": "AOBT_a"})
m = nm.merge(cand, on=["FLIGHT", "ADEP", "ADES"], how="inner")
m["dt"] = (m.T_arr - m.MVT_TIME_UTC).dt.total_seconds()
m = m[(m.dt > 0) & (m.dt < 6 * 3600)].sort_values("dt").drop_duplicates("MVT_ID")
m = m[m.LOBT_a.notna() & m.AOBT_a.notna()].copy()
m["gL"] = (m.MVT_TIME_UTC - m.LOBT_a).dt.total_seconds(); m["gA"] = (m.MVT_TIME_UTC - m.AOBT_a).dt.total_seconds()
m["gS"] = (m.MVT_TIME_UTC - m.SCHED_TIME_UTC).dt.total_seconds()
m = m[((m.gS - m.gL).abs() <= 3606) & (m.gS >= 4400)]
m["new"] = np.maximum(m.gA - 51 + OFFSET, 0)
S = pd.read_parquet(inp); ids = S.MVT_ID_mvt.astype("int64")
new = ids.map(m.set_index("MVT_ID").new)
hit = new.notna().to_numpy()
old = S.TAXITIME_SEC_mvt.to_numpy().astype(float)
out = S.copy(); vals = old.copy(); vals[hit] = new[hit].to_numpy()
out["TAXITIME_SEC_mvt"] = np.round(vals).astype(S.TAXITIME_SEC_mvt.dtype)
assert out.MVT_ID_mvt.equals(S.MVT_ID_mvt) and out.dtypes.equals(S.dtypes) and out.notna().all().all()
out.to_parquet(outp, index=False)
d = vals[hit] - old[hit]
print(f"rows changed {hit.sum()}; old {np.round(old[hit]).astype(int).tolist()} -> new {np.round(vals[hit]).astype(int).tolist()}; "
      f"sum of squared change {np.sum(d ** 2) / 1e9:.3f} bn (= {np.sum(d ** 2) / len(S):.0f} MSE)")

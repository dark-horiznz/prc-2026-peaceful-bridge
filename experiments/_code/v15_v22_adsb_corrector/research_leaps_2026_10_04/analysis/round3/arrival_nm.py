"""Departures with no NM record whose arrival row (same FLIGHT and route, landing within 6 h, destination among the 10
airports) carries the NM record: recover NM LOBT / AOBT_3 for the departure.
In 2025 (906 rows) the departure BLOCK lies outside that LOBT +-3606 window in 97.5% (that is why the NM join failed) and
the label is within 300 s of (T - AOBT_3 - 51) in 63%.  A schedule copy is only possible when |SCHED - LOBT| > 3606.
Rule: where the copy is impossible, predict T - AOBT_3 - 51; elsewhere keep the existing prediction.
usage: python arrival_nm.py <validation preds parquet (MVT_ID, final, y)> <out_rank_table.parquet>"""
import sys
import numpy as np, pandas as pd
CACHE = "<scratch>"
APT = {"EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"}
A = pd.read_parquet(CACHE, columns=["MVT_ID", "PHASE", "ADEP", "ADES", "FLIGHT", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f", "AOBT_3_f", "TAXITIME_SEC", "split"])
dep = A[A.PHASE == "DEP"]; arr = A[A.PHASE == "ARR"]
nm = dep[dep.LOBT_f.isna() & dep.ADES.astype(str).isin(APT)]
cand = arr[["FLIGHT", "ADEP", "ADES", "MVT_TIME_UTC", "LOBT_f", "AOBT_3_f"]].rename(columns={"MVT_TIME_UTC": "T_arr", "LOBT_f": "LOBT_a", "AOBT_3_f": "AOBT_a"})
m = nm.merge(cand, on=["FLIGHT", "ADEP", "ADES"], how="inner")
m["dt"] = (m.T_arr - m.MVT_TIME_UTC).dt.total_seconds()
m = m[(m.dt > 0) & (m.dt < 6 * 3600)].sort_values("dt").drop_duplicates("MVT_ID")
h = m[m.LOBT_a.notna() & m.AOBT_a.notna()].copy()
h["gL"] = (h.MVT_TIME_UTC - h.LOBT_a).dt.total_seconds(); h["gA"] = (h.MVT_TIME_UTC - h.AOBT_a).dt.total_seconds()
h["gS"] = (h.MVT_TIME_UTC - h.SCHED_TIME_UTC).dt.total_seconds()
h["copy_possible"] = (h.gS - h.gL).abs() > 3606
h["est"] = np.maximum(h.gA - 51, 0)
h["apt"] = h.ADEP.astype(str)
t = h[h.split == "train"]
r = lambda s: float(np.sqrt(np.mean(np.square(s))))
c = t[~t.copy_possible]
print(f"2025, copy impossible: n {len(c)}, copies {int(((c.TAXITIME_SEC - c.gS).abs() <= 60).sum())}, RMSE of estimate {r(c.est - c.TAXITIME_SEC):.0f}, "
      f"median abs {np.median(np.abs(c.est - c.TAXITIME_SEC)):.0f}, share within 300 s {(np.abs(c.est - c.TAXITIME_SEC) <= 300).mean():.2f}")
V = pd.read_parquet(sys.argv[1])[["MVT_ID", "final", "y"]]
q = c.merge(V, on="MVT_ID")
for tag, sel in [("all", np.ones(len(q), bool)), ("non-LIRF", (q.apt != "LIRF").to_numpy()), ("LIRF", (q.apt == "LIRF").to_numpy())]:
    g = q[sel]
    print(f"validation {tag:9s} n {len(g):3d} | current RMSE {r(g.final - g.y):7.1f} | estimate RMSE {r(g.est - g.y):7.1f} | "
          f"SSE change {((g.est - g.y) ** 2).sum() / 1e9 - ((g.final - g.y) ** 2).sum() / 1e9:+.4f} bn")
big = (c.TAXITIME_SEC - c.est).abs() > 1800
print("2025 rows where the estimate misses by > 30 min:", int(big.sum()), "of", len(c))
print(c[big][["apt", "FLIGHT", "TAXITIME_SEC", "est", "gS", "gL", "gA"]].round(0).head(20).to_string())
rk = h[(h.split == "rank") & ~h.copy_possible][["MVT_ID", "apt", "est", "gA", "gL", "gS"]]
rk.to_parquet(sys.argv[2], index=False)
print("ranking rows the rule would set:", len(rk), rk.apt.value_counts().to_dict())

"""LIRF no-NM rows with MVT - SCHED > 14400 (the Rome hard-rule population): does ADS-B show where the real
takeoff happened (at MVT, ~1 day before MVT, or not seen), and does that predict the label class?"""
import os, sys, numpy as np, pandas as pd
import adsb_match as m
S = sys.argv[1]; ADIR = S + "/adsb_full/all"
A = pd.read_parquet("<scratch>",
                    columns=["MVT_ID", "PHASE", "ADEP", "FLIGHT", "CALLSIGN_f", "MVT_TIME_UTC", "SCHED_TIME_UTC", "AOBT_3_f", "TAXITIME_SEC", "split"])
d = A[(A.PHASE == "DEP") & (A.ADEP.astype(str) == "LIRF") & A.AOBT_3_f.isna()].copy()
d["gs"] = (d.MVT_TIME_UTC - d.SCHED_TIME_UTC).dt.total_seconds()
d = d[d.gs > 14400].copy()
d["mv"] = (d.MVT_TIME_UTC - pd.Timestamp("1970-01-01")).dt.total_seconds()
d["cs1"] = m.norm_cs(d.FLIGHT); d["cs2"] = m.norm_cs(d.CALLSIGN_f)
print("rows:", d.split.value_counts().to_dict())
cache = {}
def lirf_takeoffs(day):
    if day in cache: return cache[day]
    f = f"{ADIR}/adsb_{day}.parquet"
    if not os.path.exists(f): cache[day] = None; return None
    pts = m.load_points([f]); pts = pts[pts.airport == "LIRF"]
    T = m.takeoffs(pts) if len(pts) else pd.DataFrame()
    import adsb_air as aa
    P = aa.passes(pts) if len(pts) else pd.DataFrame(columns=["kind", "cs", "t0"])
    cache[day] = (T, P[P.kind == "dep"] if len(P) else P); return cache[day]
rows = []
for _, r in d.iterrows():
    found = {}
    for lag, name in [(0, "at_mvt"), (86400, "day_before")]:
        t_target = r.mv - lag
        day = pd.Timestamp(t_target, unit="s").strftime("%Y-%m-%d")
        hits = []
        for dd in {day, (pd.Timestamp(t_target, unit="s") - pd.Timedelta("1D")).strftime("%Y-%m-%d"), (pd.Timestamp(t_target, unit="s") + pd.Timedelta("1D")).strftime("%Y-%m-%d")}:
            got = lirf_takeoffs(dd)
            if got is None: continue
            T, P = got
            if len(T):
                h = T[T.cs.isin([r.cs1, r.cs2]) & ((T.t_takeoff - t_target).abs() <= 3 * 3600)]
                hits += list(h.t_takeoff - t_target)
            if len(P):
                h = P[P.cs.isin([r.cs1, r.cs2]) & ((P.t0 - t_target).abs() <= 3 * 3600)]
                hits += list(h.t0 - t_target)
        found[name] = min(hits, key=abs) if hits else np.nan
    covered = any(lirf_takeoffs(pd.Timestamp(r.mv - k, unit="s").strftime("%Y-%m-%d")) is not None for k in (0, 86400))
    rows.append((r.MVT_ID, found["at_mvt"], found["day_before"], covered))
R = d.merge(pd.DataFrame(rows, columns=["MVT_ID", "dt_at_mvt", "dt_day_before", "covered"]), on="MVT_ID")
R["state"] = np.select([R.dt_at_mvt.abs() <= 900, R.dt_day_before.abs() <= 3 * 3600, R.covered],
                       ["takeoff seen at MVT", "takeoff seen ~1 day before MVT", "covered, not seen"], "no ADS-B day")
y = R.TAXITIME_SEC
R["cls"] = np.select([(y - R.gs).abs() <= 60, y > 80000, y <= 7200], ["copy", "+24h", "normal"], "other")
tr = R[R.split == "train"]
print("\n2025 labelled rows: class by ADS-B state")
print(pd.crosstab(tr.state, tr.cls, margins=True).to_string())
print("\nmedian offsets (s) when seen:", tr.groupby("state")[["dt_at_mvt", "dt_day_before"]].median().round(0).to_string())
te = R[R.split == "rank"]
print("\n2026 ranking rows by ADS-B state:", te.state.value_counts().to_dict())
R.to_parquet(S + "/adsb_full/lirf_dayshift.parquet")

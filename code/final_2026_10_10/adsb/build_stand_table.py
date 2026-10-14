"""Stand coordinates learned from ADS-B parked positions (no labels used: STAND is an input field).

usage: python build_stand_table.py <features_all.parquet> <stands.parquet>
For every ADS-B-matched departure whose track has a long rest episode (>= PARK_LONG), the rest position is a
sample of where its STAND is.  Robust median per (airport, STAND); spread = median distance of samples to it.
"""
import os, sys, numpy as np, pandas as pd
import adsb_match as m

X = pd.read_parquet(sys.argv[1], columns=["MVT_ID", "stand_lat", "stand_lon", "rest_dur", "stand_src"])
A = pd.read_parquet(os.environ["PRC_MOVEMENTS"], columns=["MVT_ID", "ADEP", "STAND", "PHASE"])
A = A[A.PHASE == "DEP"]
S = X.merge(A, on="MVT_ID")
S = S[S.stand_lat.notna() & (S.rest_dur >= m.PARK_LONG) & S.STAND.notna()]
S["apt"] = S.ADEP.astype(str); S["STAND"] = S.STAND.astype(str)
S = S[~S.STAND.isin(["", "nan", "None", "NA"])]
rows = []
for (ap, st), g in S.groupby(["apt", "STAND"]):
    la, lo = g.stand_lat.median(), g.stand_lon.median()
    d = m._dist(g.stand_lat.to_numpy(), g.stand_lon.to_numpy(), la, lo)
    # second pass: median of samples within 60 m of the first median (drops tows / wrong-stand samples)
    k = d <= 60
    if k.sum() >= 2:
        la, lo = g.stand_lat[k].median(), g.stand_lon[k].median()
        d = m._dist(g.stand_lat.to_numpy(), g.stand_lon.to_numpy(), la, lo)
    rows.append((ap, st, la, lo, len(g), float(np.median(d)), float(np.mean(d <= 40))))
T = pd.DataFrame(rows, columns=["apt", "STAND", "st_lat", "st_lon", "n", "spread_m", "share_within_40m"])
T.to_parquet(sys.argv[2])
print(f"{len(T)} stands from {len(S):,} parked samples")
print(T.groupby("apt").agg(stands=("n", "size"), samples=("n", "sum"), stands_n5=("n", lambda s: (s >= 5).sum()),
      med_spread=("spread_m", "median"), within40=("share_within_40m", "median")).round(2).to_string())
# share of all departures whose STAND has a reliable table entry
dep = A.assign(apt=A.ADEP.astype(str), STAND=A.STAND.astype(str))
ok = T[(T.n >= 3) & (T.spread_m <= 30)][["apt", "STAND"]].assign(ok=1)
cov = dep.merge(ok, on=["apt", "STAND"], how="left").groupby("apt").ok.apply(lambda s: s.notna().mean())
print("\nshare of departures whose stand has a reliable location (n>=3, spread<=30 m):"); print(cov.round(3).to_string())

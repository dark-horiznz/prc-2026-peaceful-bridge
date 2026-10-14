"""Label-free per airport-month re-centring of OPDI timings.

The offset between an OPDI ground event and the off-block changes when OpenSky receivers change (EDDF gained a receiver
in Nov 2025; LEBL's first-taxiway offset moved ~+200 s between Jan 2025 and Jan 2026).  For each airport and calendar
month, the median of (T - AOBT_3 - 51) - o_taxi_k over departures that have both is added to o_taxi_k, so every period
is expressed on the NM AOBT_3 scale.  No labels are used; the same transform is applied to 2025 and 2026.
usage: python opdi_norm.py <match_in.parquet> <match_out.parquet>
"""
import os, sys
import numpy as np, pandas as pd

inp, outp = sys.argv[1:3]
CACHE = os.environ["PRC_MOVEMENTS"]
K = ["first", "grd1", "twy1", "park", "rwy"]
M = pd.read_parquet(inp)
A = pd.read_parquet(CACHE, columns=["MVT_ID", "MVT_TIME_UTC", "AOBT_3_f"])
M = M.merge(A, on="MVT_ID", how="left")
M["ym"] = M.MVT_TIME_UTC.dt.year * 100 + M.MVT_TIME_UTC.dt.month
proxy = (M.MVT_TIME_UTC - M.AOBT_3_f).dt.total_seconds() - 51
for k in K:
    c = "o_taxi_" + k
    off = (proxy - M[c]).where(M[c].notna() & proxy.notna())
    cell = off.groupby([M.apt, M.ym]).transform(lambda s: s.median() if s.notna().sum() >= 50 else np.nan)
    apt_all = off.groupby(M.apt).transform("median")
    lag = cell.fillna(apt_all)
    M[c] = M[c] + lag
    print(f"{k}: rows {M[c].notna().sum():,}; offset by airport-month (median of cells):",
          off.groupby([M.apt, M.ym]).median().groupby(level=0).agg(["min", "max"]).round(0).to_dict("index"))
M.drop(columns=["MVT_TIME_UTC", "AOBT_3_f", "ym"]).to_parquet(outp, index=False)

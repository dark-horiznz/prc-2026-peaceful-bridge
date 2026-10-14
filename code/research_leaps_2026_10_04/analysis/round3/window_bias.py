"""Residual of the v18 recipe (validation OOF) by position inside the LOBT window; how many test rows sit in each band."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adsb"))
import numpy as np, pandas as pd
CACHE = "<scratch>"
A = pd.read_parquet(CACHE, columns=["MVT_ID", "PHASE", "MVT_TIME_UTC", "LOBT_f", "BLOCK_TIME_UTC", "TAXITIME_SEC", "split", "ADEP"])
A = A[A.PHASE == "DEP"]; A["gL"] = (A.MVT_TIME_UTC - A.LOBT_f).dt.total_seconds()
tr = A[A.split == "train"]
# full-year evidence: label - (gL - 3606) for rows with gL > 3606, by gL band
tr = tr[tr.gL > 3000].copy(); tr["lo"] = np.maximum(tr.gL - 3606, 0); tr["above_lo"] = tr.TAXITIME_SEC - tr.lo
tr["band"] = pd.cut(tr.gL, [3000, 3606, 4200, 4800, 5400, 6000, 7200, 1e6])
print("2025 all months: label minus lower edge, by T-LOBT band")
print(tr.groupby("band", observed=True).above_lo.describe(percentiles=[.1, .5, .9]).round(0).to_string())
rk = A[A.split == "rank"]
print("test rows per band:", pd.cut(rk.gL, [3000, 3606, 4200, 4800, 5400, 6000, 7200, 1e6]).value_counts().sort_index().to_dict())

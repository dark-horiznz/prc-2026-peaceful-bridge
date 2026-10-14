"""Three-system blend for the ranking file (5 Oct 2026).

A = v18 (old base + corrector + round-3), B = v19 base + Rome head + round-3, C = v21 base + Rome head + round-3.
Weights (wA, wB, wC) default 0.3 / 0.3 / 0.4: chosen on Jan+Jul 2025 validation, identical when chosen on Jan alone and on Jul alone.
Rows with no ADS-B and no OPDI evidence at airports other than Rome (LIRF) take system A only: A is better there in both months
(other|none RMSE 188 vs 192).  Per-group weights were NOT used: they flip between Jan and Jul.
Every system already sits inside the LOBT window and carries the same 22 Rome hedge rows and the same LIRF arrival-rule rows, so a
convex combination stays inside the window and keeps those values.

usage: python blend3.py <A.parquet> <B.parquet> <C.parquet> <features_425.parquet> <opdi_match_2026n.parquet> <out.parquet> [wA wB wC]
Output has A's template order and dtypes (MVT_ID_mvt, TAXITIME_SEC_mvt int32).
"""
import sys
import numpy as np
import pandas as pd

fa, fb, fc, feat, op26, out = sys.argv[1:7]
wA, wB, wC = (float(x) for x in sys.argv[7:10]) if len(sys.argv) >= 10 else (0.3, 0.3, 0.4)
assert abs(wA + wB + wC - 1) < 1e-9
CACHE = "<scratch>"

A = pd.read_parquet(fa)
sysd = {}
for k, f in (("A", fa), ("B", fb), ("C", fc)):
    d = pd.read_parquet(f)
    assert len(d) == 344841 and d.MVT_ID_mvt.is_unique and set(d.MVT_ID_mvt) == set(A.MVT_ID_mvt), f
    sysd[k] = d.set_index("MVT_ID_mvt").TAXITIME_SEC_mvt.loc[A.MVT_ID_mvt].to_numpy().astype(float)

F = pd.read_parquet(feat, columns=["MVT_ID", "split", "t_takeoff", "partial"])
F = F[F.split == "rank"].merge(pd.read_parquet(op26, columns=["MVT_ID", "o_taxi_grd1", "o_taxi_twy1"]), on="MVT_ID", how="left")
F = F.merge(pd.read_parquet(CACHE, columns=["MVT_ID", "ADEP"]), on="MVT_ID", how="left")
F = F.set_index(F.MVT_ID.astype("int64")).loc[A.MVT_ID_mvt.astype("int64")]
ev = (F.t_takeoff.notna() | (F.partial == 1) | F.o_taxi_grd1.notna() | F.o_taxi_twy1.notna()).to_numpy()
rome = (F.ADEP.astype(str) == "LIRF").to_numpy()
a_only = ~ev & ~rome

blend = wA * sysd["A"] + wB * sysd["B"] + wC * sysd["C"]
blend = np.where(a_only, sysd["A"], blend)
res = A.copy(); res["TAXITIME_SEC_mvt"] = np.maximum(np.round(blend), 0).astype("int32")
assert res.MVT_ID_mvt.equals(A.MVT_ID_mvt) and res.dtypes.equals(A.dtypes) and res.notna().all().all() and len(res) == 344841
res.to_parquet(out, index=False)

v = res.TAXITIME_SEC_mvt.to_numpy().astype(float)
print(f"rows A-only (no evidence, not Rome): {a_only.sum():,} ({a_only.mean():.1%}); evidence rows {ev.sum():,}; Rome rows {rome.sum():,}")
for k in "ABC":
    d = v - sysd[k]; print(f"  blend vs {k}: RMS diff {np.sqrt((d ** 2).mean()):6.1f} s | mean {d.mean():+.2f} s | rows differing {(d != 0).sum():,}")
for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
    d = sysd[a] - sysd[b]; print(f"  {a} vs {b}: RMS diff {np.sqrt((d ** 2).mean()):6.1f} s")
print("wrote", out)

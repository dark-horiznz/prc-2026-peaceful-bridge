"""Average the base-model components of several runs of the same notebook that used different seeds (e.g. seeds 0,1 of
prc-2026-final-train-f and seeds 2,3 of prc-2026-final-train-f2): the notebook already averages its seeds linearly, so the
mean of the runs' components equals one run with all seeds.
usage: python average_components.py <out.parquet> <rank_components.parquet> <rank_components.parquet> [...]"""
import sys
import numpy as np, pandas as pd
out, files = sys.argv[1], sys.argv[2:]
F = [pd.read_parquet(f) for f in files]; base = F[0].copy()
model_cols = [c for c in base.columns if c.startswith(("catboost_", "xgboost_"))]
for f in F[1:]:
    assert f.MVT_ID.equals(base.MVT_ID) and list(f.columns) == list(base.columns)
    other = [c for c in base.columns if c not in model_cols and c != "MVT_ID"]
    assert all(np.allclose(f[c].astype(float), base[c].astype(float), equal_nan=True) for c in other if base[c].dtype.kind in "fiub")
for c in model_cols:
    base[c] = np.mean([f[c].to_numpy(float) for f in F], axis=0)
    print(c, "RMS difference between runs:", " ".join(f"{np.sqrt(np.mean((f[c].to_numpy(float) - F[0][c].to_numpy(float)) ** 2)):.4g}" for f in F[1:]))
base.to_parquet(out, index=False); print("wrote", out, base.shape)

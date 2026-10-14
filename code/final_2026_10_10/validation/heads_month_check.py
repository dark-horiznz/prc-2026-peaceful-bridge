"""Do the Kumo and AutoGluon normal-taxi heads (weights fixed on January / July: Kumo 0.4, AG 0.15) also help on other months?
Applies the production head steps to system F's 2025 out-of-fold predictions of the held-out months and reports RMSE.

usage: python heads_month_check.py <F_heads.parquet> <F_val_prestack.parquet> <kumo_holdout.parquet[,more]> <ag_holdout.parquet> <months e.g. 2,6>
  F_heads: p, n, override of every 2025 row (post_v23 output); F_val_prestack: system F before the stacker (heads are only
  present in Jan / Jul rows of it, so for other months it is the pre-head prediction); holdouts: predictions for the
  held-out months from fits / contexts that excluded them.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "post"))
import postlib as L
H = pd.read_parquet(sys.argv[1]); P = pd.read_parquet(sys.argv[2])
K = pd.concat([pd.read_parquet(f) for f in sys.argv[3].split(",")], ignore_index=True)[["MVT_ID", "n_kumo"]]
A = pd.read_parquet(sys.argv[4]); acol = "n_LightGBMXT" if "n_LightGBMXT" in A else "n_ag"
months = [int(m) for m in sys.argv[5].split(",")]
D = P[P.mo.isin(months)][["MVT_ID", "y", "mo", "apt", "final"]].merge(H[["MVT_ID", "p", "n", "override"]], on="MVT_ID")
D = D.merge(K, on="MVT_ID", how="left").merge(A[["MVT_ID", acol]], on="MVT_ID", how="left")
y = D.y.to_numpy(float); p = D.p.to_numpy(float); n = D.n.to_numpy(float); ov = D.override.to_numpy(bool)
base = D.final.to_numpy(float)
kum = L.kumo_step(base, p, n, ov, D.n_kumo.to_numpy(float), np.full(len(D), np.nan))
ag = L.ag_step(kum, p, n, ov, D[acol].to_numpy(float))
ag_only = L.ag_step(base, p, n, ov, D[acol].to_numpy(float))
o = y <= 7200
rm = lambda a, m: np.sqrt(np.mean((a[m] - y[m]) ** 2))
print(f"rows {len(D):,} | Kumo cover {D.n_kumo.notna().mean():.3f} | AG cover {D[acol].notna().mean():.3f}")
for nm, m in [("all", np.ones(len(D), bool)), ("ordinary (y<=7200)", o)] + [(f"month {mm}", (D.mo == mm).to_numpy()) for mm in months]:
    print(f"{nm:20s} base {rm(base, m):8.2f} | +Kumo {rm(kum, m):8.2f} | +Kumo+AG {rm(ag, m):8.2f} | AG only {rm(ag_only, m):8.2f}")
print("by airport, ordinary RMSE base -> +Kumo+AG:")
print(pd.DataFrame({"apt": D.apt, "b": (base - y) ** 2, "a": (ag - y) ** 2})[o].groupby("apt").mean().pow(.5).round(1).T.to_string())

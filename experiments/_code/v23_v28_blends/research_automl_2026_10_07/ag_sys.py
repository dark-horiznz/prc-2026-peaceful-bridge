"""Add a neural normal-branch move to a Kumo-blended post system (post_k2 ekr / fkr):
   final_N = final_K + wt * (1 - p) * (n_nn - n)   on rows with an NN prediction and no hard override (p, n, override from the base tag).
usage: nn_sys.py <base_post_dir> <base_tag> <k_post_dir> <k_tag> <out_dir> <out_tag> <wt> <nn_holdout.parquet> <nn_rank.parquet> <col>"""
import sys, os, numpy as np, pandas as pd
bp, bt, kp, kt, out, to = sys.argv[1:7]; wt = float(sys.argv[7]); fh, fr, col = sys.argv[8:11]
os.makedirs(out, exist_ok=True)
for ph, fnn, c in [("val", fh, "final"), ("rank", fr, "pred")]:
    B = pd.read_parquet(f"{bp}/{ph}_{bt}.parquet")[["MVT_ID", "p", "n", "override"]]
    K = pd.read_parquet(f"{kp}/{ph}_{kt}.parquet")
    N = pd.read_parquet(fnn)[["MVT_ID", col]]
    X = K.merge(B, on="MVT_ID", how="left").merge(N, on="MVT_ID", how="left")
    assert len(X) == len(K)
    has = X[col].notna() & ~X.override.fillna(True).astype(bool) & X.n.notna()
    X[c] = np.where(has, np.maximum(X[c] + wt * (1 - X.p) * (X[col] - X.n), 0), X[c])
    X[K.columns].to_parquet(f"{out}/{ph}_{to}.parquet", index=False)
    if ph == "val":
        jj = X.mo.isin([1, 7]); print(f"{to}: Jan+Jul RMSE {np.sqrt(((X[c] - X.y)[jj] ** 2).mean()):.3f}; rows moved {has[jj].mean():.4f}")
    else:
        print(f"{to}: rank rows moved {has.sum():,} of {len(X):,}")

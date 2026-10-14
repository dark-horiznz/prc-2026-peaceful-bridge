"""System prediction after the neighbour-aggregate stacker: pred = AG-stage prediction, + 0.5 * stacker correction on non-Rome
departures predicted <= 3000 s (v28 rule).  usage: python apply_stacker.py <rank_post.parquet> <stacker_corr.parquet|none> <movements.parquet> <out.parquet>"""
import os, sys
import numpy as np, pandas as pd
C = pd.read_parquet(sys.argv[1]); out = C[["MVT_ID"]].copy(); pred = C.ag.to_numpy(float)
if sys.argv[2] != "none":
    K = pd.read_parquet(sys.argv[2]); corr = C[["MVT_ID"]].merge(K, on="MVT_ID", how="left")["corr"].clip(-1800, 1800).to_numpy()
    M = pd.read_parquet(sys.argv[3], columns=["MVT_ID", "ADEP"]); apt = C[["MVT_ID"]].merge(M, on="MVT_ID", how="left").ADEP.astype(str).to_numpy()
    mv = (apt != "LIRF") & (pred <= 3000) & np.isfinite(corr)
    pred = pred.copy(); pred[mv] = np.maximum(pred[mv] + float(os.environ.get("STACK_W", "0.5")) * corr[mv], 0)   # STACK_W: B15 "strong" run uses 0.75
    print(f"stacker moved {mv.mean():.3f} of rows; mean shift {np.mean(0.5 * corr[mv]):+.2f} s")
out["pred"] = pred; out.to_parquet(sys.argv[4], index=False)

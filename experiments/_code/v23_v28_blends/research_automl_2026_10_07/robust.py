"""Per-month stability of the AutoGluon move on the v27 F half (fkr), fixed Kumo weight .4 (as in v27)."""
import numpy as np, pandas as pd
S = "<scratch>"
A = "<scratch>"
B = pd.read_parquet(f"{S}/post_v26dk/val_v26dk.parquet")[["MVT_ID", "mo", "apt", "y", "p", "n", "override"]]
fk = pd.read_parquet(f"{S}/post_k2/val_fkr.parquet")[["MVT_ID", "final"]].rename(columns={"final": "fkr"})
G = pd.read_parquet(A)
X = B.merge(fk, on="MVT_ID").merge(G, on="MVT_ID", how="left"); X = X[X.mo.isin([1, 7])]
ov = X.override.astype(bool).to_numpy(); y = X.y.to_numpy(); f0 = X.fkr.to_numpy(); p = X.p.to_numpy(); n = X.n.to_numpy()
rm = lambda e: float(np.sqrt(np.mean(np.square(e))))
def mv(col): return np.where(ov | X[col].isna(), 0.0, (1 - p) * (X[col].to_numpy() - n))
J = (X.mo == 1).to_numpy(); L = ~J
print(f"v27-F  all {rm(f0 - y):.3f}  Jan {rm((f0 - y)[J]):.3f}  Jul {rm((f0 - y)[L]):.3f}")
for col in ["n_LightGBMXT", "n_ag", "n_NeuralNetFastAI"]:
    d = mv(col)
    for wt in [.1, .2, .3]:
        e = np.maximum(f0 + wt * d, 0) - y
        print(f"{col:20s} wt {wt}: all {rm(e):.3f}  Jan {rm(e[J]):.3f}  Jul {rm(e[L]):.3f}")
# combo XT + FastAI
d1, d2 = mv("n_LightGBMXT"), mv("n_NeuralNetFastAI")
best = min(((a, b) for a in np.arange(0, .41, .05) for b in np.arange(0, .31, .05)), key=lambda w: rm(np.maximum(f0 + w[0] * d1 + w[1] * d2, 0) - y))
for nm, m, o in [("Jan->Jul", J, L), ("Jul->Jan", L, J)]:
    w = min(((a, b) for a in np.arange(0, .41, .05) for b in np.arange(0, .31, .05)), key=lambda w: rm((np.maximum(f0 + w[0] * d1 + w[1] * d2, 0) - y)[m]))
    print(f"XT+FastAI {nm}: pick {np.round(w,2)} -> {rm((np.maximum(f0 + w[0] * d1 + w[1] * d2, 0) - y)[o]):.3f}")
print("XT+FastAI in-sample best", np.round(best, 2), round(rm(np.maximum(f0 + best[0] * d1 + best[1] * d2, 0) - y), 3))
# per airport at XT wt .2
e0 = f0 - y; e1 = np.maximum(f0 + .2 * d1, 0) - y
t = pd.DataFrame({"apt": X.apt.to_numpy(), "mo": X.mo.to_numpy(), "s0": e0 ** 2, "s1": e1 ** 2}).groupby(["apt", "mo"])[["s0", "s1"]].mean() ** .5
t["d"] = t.s1 - t.s0
print(t.d.unstack().round(2))
# day-block bootstrap of the gain
day = pd.factorize(X.MVT_ID.astype(str).str[:0] + X.mo.astype(str))[0]

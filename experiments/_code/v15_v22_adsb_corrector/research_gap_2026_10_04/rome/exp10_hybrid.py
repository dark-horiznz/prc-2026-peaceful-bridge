"""Exp 10: 12-month out-of-fold comparison on Rome no-NM rows within one framework:
(a) LightGBM on production-like features (+flight/op TE), (b) dedicated logistic (airline x destination x rF x gap), (c) their average.
Normal branch = constant 1150 s; rows with y>85000 excluded; rules: none (pure mixtures), then hybrid with 'predict g when gap>14400'."""
import numpy as np, pandas as pd, lightgbm as lgb
exec(open("exp3_classifier.py").read().split("res = {}")[0])
o = pd.read_parquet("exp9_oof.parquet").rename(columns={"MVT_ID": "MVT_ID_k"}).drop(columns=["y", "g", "cp"])
P2 = {**P, "seed": 1}
pl = pd.Series(np.nan, index=X.index)
for fold in FOLDS:
    trm = [m for m in range(1, 13) if m not in fold]
    new = pd.concat([add_te(X, trm, "Fl", "f"), add_te(X, trm, "Op", "o")], axis=1)
    D = pd.concat([X, new], axis=1); feats = base + list(new.columns)
    tr = D[D.lbl & D.mo.isin(trm)]; te = D[D.lbl & D.mo.isin(fold)]
    pl.loc[te.index] = np.mean([lgb.train({**P, "seed": s}, lgb.Dataset(tr[feats], tr.cp), 220).predict(te[feats]) for s in range(2)], axis=0)
X["p_lgb"] = pl
M = X.merge(o, left_on="MVT_ID", right_on="MVT_ID_k")
M = M[M.p_lgb.notna()]
print("rows", len(M))
y, g = M.y.values, M.g_SCHED.values
def sse(p, mask=None):
    e = (p * g + (1 - p) * 1150.0 - y) ** 2
    return (e if mask is None else e[mask]).sum() / 1e9
pn, pc = M["all (C=3)"].values, None
cand = {"LightGBM (a)": M.p_lgb.values, "logistic (b)": pn, "average (c)": 0.5 * M.p_lgb.values + 0.5 * pn}
hi = g > 14400
print("%-16s %8s %12s %12s" % ("", "all rows", "gap<=14400", "gap>14400"))
for k, p in cand.items(): print("%-16s %8.2f %12.2f %12.2f" % (k, sse(p), sse(p, ~hi), sse(p, hi)))
rule = np.where(hi, g, 1150.0)
print("always g if gap>14400 else 1150: %.2f (<=14400: %.2f, >14400: %.2f)" % (((rule - y) ** 2).sum() / 1e9, ((rule - y)[~hi] ** 2).sum() / 1e9, ((rule - y)[hi] ** 2).sum() / 1e9))
for k, p in cand.items():
    pred = np.where(hi, g, p * g + (1 - p) * 1150.0); print("hybrid rule(>14400)+%-14s %.2f" % (k, ((pred - y) ** 2).sum() / 1e9))
# per-fold consistency of (c) vs (a)
M["mo"] = M.mo.astype(int)
r = []
for fold in FOLDS:
    mk = M.mo.isin(fold).values
    r.append((fold, sse(cand["LightGBM (a)"], mk & ~hi), sse(cand["logistic (b)"], mk & ~hi), sse(cand["average (c)"], mk & ~hi)))
print(pd.DataFrame(r, columns=["fold", "lgb", "logit", "avg"]).round(2).to_string())

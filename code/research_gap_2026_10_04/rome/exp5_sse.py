"""Exp 5: translate classifier gains into SSE on the production validation (Jan+Jul 2025, Rome).
Mixture = p*g + (1-p)*n with the production normal branch n; the 6 shift rows (y>85000) are excluded, as in exp1."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
exec(open("exp3_classifier.py").read().split("P = dict(")[0])        # data prep + add_te from exp3
VAL = sys.argv[1]
v = pd.read_parquet(VAL); v = v[v.apt == "LIRF"][["MVT_ID", "p", "n", "final"]].rename(columns={"p": "p_prod"})
fold = (1, 7); trm = [m for m in range(1, 13) if m not in fold]
new = pd.concat([add_te(X, trm, "Fl", "f"), add_te(X, trm, "Op", "o")], axis=1)
D = pd.concat([X, new], axis=1)
tr = D[D.lbl & D.mo.isin(trm)]
te = D[D.lbl & D.mo.isin(fold)].merge(v, on="MVT_ID").reset_index(drop=True)
P = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=8)
preds = {}
for tag, feats in [("dedicated base", base), ("dedicated +flight/op TE", base + list(new.columns))]:
    preds[tag] = np.mean([lgb.train({**P, "seed": s}, lgb.Dataset(tr[feats], tr.cp), 220).predict(te[feats]) for s in range(3)], axis=0)
preds["production p"] = te.p_prod.values
preds["avg(prod, dedicated+TE)"] = 0.5 * te.p_prod.values + 0.5 * preds["dedicated +flight/op TE"]
w = te.y.values < 85000
g = te.g_SCHED.values; n = te.n.values; y = te.y.values
def sse(p, mask): return ((p * g + (1 - p) * n - y)[mask] ** 2).sum() / 1e9
nm = (te.nm.values == 0)
print("rows %d (non-shift), NM-missing %d.  final (production, with rules) SSE %.2f  [NM-miss %.2f, NM-present %.2f]" % (
    w.sum(), (w & nm).sum(), ((te.final.values - y)[w] ** 2).sum() / 1e9, ((te.final.values - y)[w & nm] ** 2).sum() / 1e9, ((te.final.values - y)[w & ~nm] ** 2).sum() / 1e9))
for k, p in preds.items():
    print(f"{k:28s} mixture SSE {sse(p, w):.2f}  [NM-miss {sse(p, w & nm):.2f}, NM-present {sse(p, w & ~nm):.2f}]")
print("oracle class                 SSE %.2f" % ((np.where(te.cp.values == 1, g, n) - y)[w] ** 2).sum().__truediv__(1e9))

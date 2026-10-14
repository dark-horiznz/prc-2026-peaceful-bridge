"""Exp 16: robustness of 'SSE recalibration of a log-loss copy probability' across 12 months.
Uses the out-of-fold log-loss p and out-of-fold n from exp13 (all Rome rows, every month held out once). Stage-2 (lp,g,n,g-n,nm) is trained on the
OTHER folds' out-of-fold rows and applied to the held-out fold: honest leave-fold-out transfer."""
import numpy as np, pandas as pd, lightgbm as lgb
o = pd.read_parquet("exp13_oof.parquet")
o["lp"] = np.log(o.p_log.clip(1e-5, 1 - 1e-5) / (1 - o.p_log.clip(1e-5, 1 - 1e-5))); o["gn"] = o.g - o.n
F = ["lp", "g", "n", "gn", "nm"]
sig = lambda z: 1 / (1 + np.exp(-z))
P = dict(objective="regression", learning_rate=0.05, num_leaves=7, min_data_in_leaf=80, feature_fraction=0.9, lambda_l2=10, verbose=-1, num_threads=8)
def fit(a, rounds):
    ga, na, ya, lpa = a.g.values, a.n.values, a.y.values, a.lp.values
    def obj(pred, ds):
        p = sig(lpa + pred); r = p * ga + (1 - p) * na - ya; d = ga - na
        return 2 * r * d * p * (1 - p) / 1e4, np.maximum(2 * (d * p * (1 - p)) ** 2, 1e3) / 1e4
    return lgb.train({**P, "objective": obj}, lgb.Dataset(a[F], np.zeros(len(a))), rounds)
rows = []
for rounds in [40, 80, 160]:
    tot0 = tot1 = 0; per = []
    for f in o.fold.unique():
        a, b = o[o.fold != f], o[o.fold == f]
        m = fit(a, rounds); p2 = sig(b.lp.values + m.predict(b[F], raw_score=True))
        e0 = ((b.p_log.values * b.g.values + (1 - b.p_log.values) * b.n.values - b.y.values) ** 2).sum() / 1e9
        e1 = ((p2 * b.g.values + (1 - p2) * b.n.values - b.y.values) ** 2).sum() / 1e9
        per.append((f, round(e0, 2), round(e1, 2), round(100 * (1 - e1 / e0), 1))); tot0 += e0; tot1 += e1
    rows.append((rounds, tot0, tot1, 100 * (1 - tot1 / tot0), per))
for r in rows: print("rounds %d: SSE %.2f -> %.2f (%.1f%% lower); per fold (fold, before, after, %%): %s" % r)

"""Exp 15: does the stage-2 SSE recalibration transfer across months (train Jan -> test Jul, train Jul -> test Jan)?"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
src = open("exp14_recal.py").read().split("sig = lambda")[0]
exec(src)
sig = lambda z: 1 / (1 + np.exp(-z))
P = dict(objective="regression", learning_rate=0.05, num_leaves=7, min_data_in_leaf=80, feature_fraction=0.9, lambda_l2=10, verbose=-1, num_threads=8)
mo = w.MVT_TIME_UTC_mvt.dt.month.values
def fit_predict(a, b, rounds=60):
    ga, na, ya, lpa = a.g.values, a.n.values, a.y.values, a.lp.values
    def obj(pred, ds):
        p = sig(lpa + pred); r = p * ga + (1 - p) * na - ya; d = ga - na
        return 2 * r * d * p * (1 - p) / 1e4, np.maximum(2 * (d * p * (1 - p)) ** 2, 1e3) / 1e4
    m = lgb.train({**P, "objective": obj}, lgb.Dataset(a[F], np.zeros(len(a))), rounds)
    return sig(b.lp.values + m.predict(b[F], raw_score=True))
for tr_m, te_m in [(1, 7), (7, 1)]:
    a = w[mo == tr_m]; b = w[mo == te_m]
    p2 = fit_predict(a, b)
    e0 = ((b.p.values * b.g.values + (1 - b.p.values) * b.n.values - b.y.values) ** 2).sum() / 1e9
    e1 = ((p2 * b.g.values + (1 - p2) * b.n.values - b.y.values) ** 2).sum() / 1e9
    print("train month %d -> test month %d: base mixture SSE %.3f -> %.3f (%.1f%% lower)  rows %d" % (tr_m, te_m, e0, e1, 100 * (1 - e1 / e0), len(b)))

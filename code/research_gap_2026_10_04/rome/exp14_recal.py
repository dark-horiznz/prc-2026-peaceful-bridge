"""Exp 14: stage-2 recalibration of the production copy probability on the scored loss (Rome rows, Jan+Jul 2025 OOF).
p' = sigmoid(logit p + f(x)), f a small LightGBM trained with the squared error of the mixture p'*g + (1-p')*n, day-grouped 10-fold CV.
Reports SSE of the base mixture before the ADS-B corrector, so it is comparable between p and p'."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
VAL = sys.argv[1]
RAW = "<scratch>"
v = pd.read_parquet(VAL); v = v[v.apt == "LIRF"].copy()
raw = pd.concat([pd.read_parquet(RAW + f"training_2025-0{m}-01_2025-0{m+1}-01.parquet", columns=["MVT_ID_mvt", "MVT_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt", "BLOCK_TIME_UTC_mvt", "AOBT_3_flt", "LOBT_flt", "ADES_mvt", "STAND_mvt", "FLIGHT_mvt"]) for m in (1, 7)])
v = v.merge(raw, left_on="MVT_ID", right_on="MVT_ID_mvt").reset_index(drop=True)
v["g"] = (v.MVT_TIME_UTC_mvt - v.SCHED_TIME_UTC_mvt).dt.total_seconds()
v["cp"] = ((v.BLOCK_TIME_UTC_mvt - v.SCHED_TIME_UTC_mvt).abs() <= pd.Timedelta("6s")).astype(int)
v["nm"] = v.AOBT_3_flt.notna().astype(int)
v["lp"] = np.log(v.p.clip(1e-5, 1 - 1e-5) / (1 - v.p.clip(1e-5, 1 - 1e-5)))
v["gn"] = v.g - v.n
loc = v.SCHED_TIME_UTC_mvt.dt.tz_convert("Europe/Rome"); v["hour"] = loc.dt.hour
v["ades1"] = pd.factorize(v.ADES_mvt.fillna("?").str[:2])[0]
F = ["lp", "g", "n", "gn", "nm", "gL", "hour", "ades1"]
use = (~v.override) & (v.y < 85000)
w = v[use].reset_index(drop=True)
print("rows", len(w), " material-copy rows", ((w.cp == 1) & (w.gn.abs() > 600)).sum())
sig = lambda z: 1 / (1 + np.exp(-z))
oof = np.zeros(len(w)); P = dict(objective="regression", learning_rate=0.03, num_leaves=7, min_data_in_leaf=80, feature_fraction=0.9, lambda_l2=10, verbose=-1, num_threads=8)
def run(rounds, lr):
    z = np.zeros(len(w))
    for tr, te in GroupKFold(10).split(w, groups=w.day):
        a, b = w.iloc[tr], w.iloc[te]
        ga, na, ya, lpa = a.g.values, a.n.values, a.y.values, a.lp.values
        def obj(pred, ds):
            p = sig(lpa + pred); r = p * ga + (1 - p) * na - ya; d = ga - na
            return 2 * r * d * p * (1 - p) / 1e4, np.maximum(2 * (d * p * (1 - p)) ** 2, 1e3) / 1e4
        m = lgb.train({**P, "objective": obj, "learning_rate": lr}, lgb.Dataset(a[F], np.zeros(len(a)), init_score=np.zeros(len(a))), rounds)
        z[te] = m.predict(b[F], raw_score=True)
    return z
y, g, n = w.y.values, w.g.values, w.n.values
def sse(p, mask=None):
    e = (p * g + (1 - p) * n - y) ** 2; return (e if mask is None else e[mask]).sum() / 1e9
nm = w.nm.values == 1
print("base mixture SSE with production p: %.3f (NM present %.3f, missing %.3f); oracle class %.3f" % (sse(w.p.values), sse(w.p.values, nm), sse(w.p.values, ~nm), (((np.where(w.cp == 1, g, n)) - y) ** 2).sum() / 1e9))
for rounds, lr in [(60, 0.05), (150, 0.05), (300, 0.05)]:
    z = run(rounds, lr); p2 = sig(w.lp.values + z)
    print("recalibrated (%d rounds): SSE %.3f (NM present %.3f, missing %.3f)  [%.1f%% lower]" % (rounds, sse(p2), sse(p2, nm), sse(p2, ~nm), 100 * (1 - sse(p2) / sse(w.p.values))))

# ---- translate into the final system: final' = clip(final + (mix' - mix), window)
z = run(60, 0.05); p2 = sig(w.lp.values + z)
mix = w.p.values * g + (1 - w.p.values) * n; mix2 = p2 * g + (1 - p2) * n
print("check base == p*g+(1-p)*n (median abs diff): %.3f ; nocopy col vs base" % np.median(np.abs(w.base.values - mix)))
W = 3606.0
def clip(pred, gL): return np.where(np.isnan(gL), pred, np.clip(pred, np.maximum(gL - W, 0), gL + W))
fin = w.final.values; gLv = w.gL.values
fin2 = clip(fin + (mix2 - mix), gLv); fin2 = np.maximum(fin2, 0)
print("final SSE on these rows: production %.3f -> with recalibrated p %.3f  (%.1f%% lower)" % (((fin - y) ** 2).sum() / 1e9, ((fin2 - y) ** 2).sum() / 1e9, 100 * (1 - ((fin2 - y) ** 2).sum() / ((fin - y) ** 2).sum())))
for name, msk in [("NM present", nm), ("NM missing", ~nm)]:
    print("  %s: %.3f -> %.3f" % (name, ((fin - y)[msk] ** 2).sum() / 1e9, ((fin2 - y)[msk] ** 2).sum() / 1e9))
w["fin2"] = fin2
w[["MVT_ID", "day", "y", "g", "n", "p", "final", "fin2", "nm", "cp"]].assign(p2=p2).to_parquet("exp14_oof.parquet")

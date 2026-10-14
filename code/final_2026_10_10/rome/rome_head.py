"""Rome SSE-trained copy head: trained on all twelve 2025 months, predicts the 2026 ranking rows.
Same recipe as exp13: logloss LightGBM (init) + squared-error fine-tuning of the mixture p*g+(1-p)*n with an out-of-fold n.
Writes rome_head_test.parquet (MVT_ID, p_head, p_logloss, n_own)."""
import os, numpy as np, pandas as pd, lightgbm as lgb
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp3_classifier.py")).read().split("res = {}")[0]
exec(src)
X0 = X.copy()
X0.loc[~X0.lbl, "mo"] = 0                                  # ranking rows (2026) must not collide with training months 1/7
rk = X0[X0.split.eq("rank")].copy(); tr0 = X0[X0.lbl & (X0.y < 85000)].copy()
print("train rows", len(tr0), "rank rows", len(rk))
RP = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=8)
sig = lambda z: 1 / (1 + np.exp(-z))
months = list(range(1, 13))
allD = pd.concat([tr0, rk])
new = pd.concat([add_te(allD, months, "Fl", "f"), add_te(allD, months, "Op", "o")], axis=1)
D = pd.concat([allD, new], axis=1); feats = base + list(new.columns)
tr = D[D.mo.isin(months) & D.lbl].copy(); te = D[D.mo.eq(0)].copy()
def fit_n(df, rounds): s = df[df.cp == 0]; return lgb.train(RP, lgb.Dataset(s[feats], s.y.clip(upper=7200)), rounds)
n_oof = np.zeros(len(tr)); mos = tr.mo.values
for grp in [months[0::3], months[1::3], months[2::3]]:
    msk = np.isin(mos, grp); n_oof[msk] = fit_n(tr[~msk], 150).predict(tr.loc[msk, feats])
tr["n"] = n_oof; te["n_own"] = fit_n(tr, 250).predict(te[feats])
gtr, ntr, ytr = tr.g_SCHED.values, tr.n.values, tr.y.values
zl, zs = [], []
for seed in range(3):
    ma = lgb.train({**P, "seed": seed}, lgb.Dataset(tr[feats], tr.cp), 220)
    za = ma.predict(tr[feats], raw_score=True)
    def obj(preds, ds):
        p = sig(preds); r = p * gtr + (1 - p) * ntr - ytr; d = gtr - ntr
        return 2 * r * d * p * (1 - p) / 1e4, np.maximum(2 * (d * p * (1 - p)) ** 2, 1e3) / 1e4
    mb = lgb.train({**P, "objective": obj, "learning_rate": 0.03, "min_data_in_leaf": 60, "num_leaves": 15, "seed": seed + 10}, lgb.Dataset(tr[feats], tr.cp, init_score=za), 150)
    z0 = ma.predict(te[feats], raw_score=True); zl.append(z0); zs.append(z0 + mb.predict(te[feats], raw_score=True))
te["p_logloss"] = sig(np.mean(zl, axis=0)); te["p_head"] = sig(np.mean(zs, axis=0))
te[["MVT_ID", "p_head", "p_logloss", "n_own", "g_SCHED", "nm"]].to_parquet(os.environ.get("PRC_ROME_OUT", "rome_head_test.parquet"))
print(te[["p_head", "p_logloss"]].describe().round(3))

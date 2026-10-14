"""Exp 13: train the Rome copy probability directly on the quantity that is scored.
pred = p*g + (1-p)*n; a (logloss) vs b (squared-error objective on the mixture, warm-started from a). n = LightGBM regression on non-copy rows
(out-of-fold inside the training months). 6 month-pair folds, all Rome rows with y<85000 (shift rows excluded)."""
import numpy as np, pandas as pd, lightgbm as lgb
exec(open("exp3_classifier.py").read().split("res = {}")[0])
X = X[X.lbl & (X.y < 85000)].reset_index(drop=True)
RP = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=8)
sig = lambda z: 1 / (1 + np.exp(-z))
def fit_n(tr, feats, rounds=250):
    s = tr[tr.cp == 0]
    return lgb.train(RP, lgb.Dataset(s[feats], s.y.clip(upper=7200)), rounds)
out = []
store = []
for fold in FOLDS:
    trm = [m for m in range(1, 13) if m not in fold]
    new = pd.concat([add_te(X, trm, "Fl", "f"), add_te(X, trm, "Op", "o")], axis=1)
    D = pd.concat([X, new], axis=1); feats = base + list(new.columns)
    tr = D[D.mo.isin(trm)].copy(); te = D[D.mo.isin(fold)].copy()
    n_oof = np.zeros(len(tr)); mos = tr.mo.values
    for grp in [trm[0::3], trm[1::3], trm[2::3]]:
        msk = np.isin(mos, grp); n_oof[msk] = fit_n(tr[~msk], feats, 150).predict(tr.loc[msk, feats])
    n_te = fit_n(tr, feats, 250).predict(te[feats])
    tr["n"] = n_oof; te["n"] = n_te
    ma = lgb.train({**P, "seed": 1}, lgb.Dataset(tr[feats], tr.cp), 220)
    za = ma.predict(tr[feats], raw_score=True); zte = ma.predict(te[feats], raw_score=True)
    gtr, ntr, ytr = tr.g_SCHED.values, tr.n.values, tr.y.values
    def obj(preds, ds):
        p = sig(preds); r = p * gtr + (1 - p) * ntr - ytr; d = gtr - ntr
        grad = 2 * r * d * p * (1 - p); hess = np.maximum(2 * (d * p * (1 - p)) ** 2, 1e3)
        return grad / 1e4, hess / 1e4
    dtr = lgb.Dataset(tr[feats], tr.cp, init_score=za)
    mb = lgb.train({**P, "objective": obj, "learning_rate": 0.03, "min_data_in_leaf": 60, "num_leaves": 15, "seed": 2}, dtr, 150)
    zb = zte + mb.predict(te[feats], raw_score=True)
    g, n, y = te.g_SCHED.values, te.n.values, te.y.values
    row = {"fold": fold}
    for k, z in [("logloss p", zte), ("SSE-trained p", zb), ("average", 0.5 * (zte + zb))]:
        p = sig(z); row[k] = ((p * g + (1 - p) * n - y) ** 2).sum() / 1e9
    row["n only"] = ((n - y) ** 2).sum() / 1e9; row["oracle"] = ((np.where(te.cp == 1, g, n) - y) ** 2).sum() / 1e9
    out.append(row); print(row, flush=True)
    store.append(pd.DataFrame({'MVT_ID': te.MVT_ID.values, 'fold': str(fold), 'g': g, 'n': n, 'y': y, 'cp': te.cp.values, 'nm': te.nm.values, 'p_log': sig(zte), 'p_sse': sig(zb)}))
R = pd.DataFrame(out); print(R.round(2).to_string()); print(R.drop(columns="fold").sum().round(2).to_dict())

pd.concat(store).to_parquet('exp13_oof.parquet')

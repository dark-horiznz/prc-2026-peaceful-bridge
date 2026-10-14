"""Exp 7: a dedicated model for Rome rows with no NM record (1,488 rows in 2025): regularised logistic regression on
airline prefix, destination, gap bands, flight NM-link rate, local night hour, stand block. Month-pair CV.
SSE is evaluated on the production validation months (Jan+Jul) with the production normal branch n."""
import sys, numpy as np, pandas as pd, glob, re
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
exec(open("exp4_nmmissing.py").read().split("M = L[(L.nm == 0)")[0])
VAL = sys.argv[1]
L["mo"] = L.MVT_TIME_UTC_mvt.dt.month
L["air"] = L.F.str[:3]
L["lg"] = np.log(L.g.clip(60))
L["night"] = ((loc.dt.hour >= 23) | (loc.dt.hour <= 4)).astype(int)
L["stand_blk"] = (L.stand_n // 100).fillna(-1).astype(int).astype(str)
NMm = L[(L.nm == 0) & (L.y < 85000)].copy().reset_index(drop=True)
GB = [-1e9, 1800, 3600, 5400, 7200, 10000, 14400, 20000, 30000, 50000, 1e9]
def design(df, fit_cols=None, min_air=6, min_ades=8, ref=None):
    ref = ref if ref is not None else df
    air = df.air.where(df.air.map(ref.air.value_counts()).fillna(0) >= min_air, "rare")
    ad = df.ades2.where(df.ades2.map(ref.ades2.value_counts()).fillna(0) >= min_ades, df.ades1)
    X = pd.concat([pd.get_dummies(pd.cut(df.g, GB), prefix="g").astype(float), pd.get_dummies(air, prefix="air").astype(float),
                   pd.get_dummies(ad, prefix="ad").astype(float), pd.get_dummies(df.stand_blk, prefix="sb").astype(float)], axis=1)
    X["rF"] = np.log(df.rF / (1 - df.rF).clip(1e-3)); X["night"] = df.night; X["lg"] = df.lg
    X.columns = [str(c) for c in X.columns]
    return X
FOLDS = [(1, 7), (2, 8), (3, 9), (4, 10), (5, 11), (6, 12)]
v = pd.read_parquet(VAL); v = v[v.apt == "LIRF"][["MVT_ID", "n", "final", "p"]].rename(columns={"p": "p_prod"})
rows = []
for C in [0.1, 0.3, 1.0]:
  for weighted in [False, True]:
    ll, auc, store = [], [], []
    for fold in FOLDS:
        tr = NMm[~NMm.mo.isin(fold)]; te = NMm[NMm.mo.isin(fold)]
        Xtr = design(tr, ref=tr); Xte = design(te, ref=tr).reindex(columns=Xtr.columns, fill_value=0.0)
        w = None
        if weighted: w = (((tr.g - 1100) ** 2) / ((tr.g - 1100) ** 2).mean()).clip(0.05, 20).values
        m = LogisticRegression(C=C, max_iter=2000).fit(Xtr, tr.cp, sample_weight=w)
        p = m.predict_proba(Xte)[:, 1]
        ll.append(log_loss(te.cp, p, labels=[0, 1])); auc.append(roc_auc_score(te.cp, p))
        if fold == (1, 7): store = te.assign(p_new=p)
    s = store.merge(v, left_on="MVT_ID_mvt", right_on="MVT_ID")
    sse_new = ((s.p_new * s.g + (1 - s.p_new) * s.n - s.y) ** 2).sum() / 1e9
    sse_prod_mix = ((s.p_prod * s.g + (1 - s.p_prod) * s.n - s.y) ** 2).sum() / 1e9
    sse_final = ((s.final - s.y) ** 2).sum() / 1e9
    rows.append((C, weighted, np.mean(ll), np.mean(auc), sse_new, sse_prod_mix, sse_final, len(s)))
print("NM-missing Rome rows (non-shift). Month-pair CV log-loss/AUC; SSE(1e9) on Jan+Jul rows with production n")
print(pd.DataFrame(rows, columns=["C", "cost-weighted", "logloss", "AUC", "SSE new mix", "SSE prod-p mix", "SSE prod final", "rows"]).round(3).to_string())

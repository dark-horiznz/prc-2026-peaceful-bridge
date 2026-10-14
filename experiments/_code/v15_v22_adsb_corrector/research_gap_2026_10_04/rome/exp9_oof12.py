"""Exp 9: 12-month out-of-fold evaluation on all Rome no-NM rows (1,4xx rows), SSE of strategies with a common simple normal branch n.
Strategies: gap-band prior only; + flight NM-link rate; + airline & destination & stand; each as logistic (cost-weighted or not)."""
import sys, numpy as np, pandas as pd
src = open("exp7_nmmissing_model.py").read().split("v = pd.read_parquet(VAL)")[0].replace("VAL = sys.argv[1]", "")
exec(src)
NMm["nrm"] = np.where(NMm.cp == 0, NMm.y, np.nan)
def band_prior(tr, te):
    b = lambda d: pd.cut(d.g, GB).astype(str)
    pr = tr.groupby(b(tr)).cp.agg(["sum", "count"]); base = tr.cp.mean()
    k = b(te).map(pr["sum"]).fillna(0); c = b(te).map(pr["count"]).fillna(0)
    return ((k + 3 * base) / (c + 3)).values
def logit(tr, te, cols_filter, C, weighted):
    Xtr = design(tr, ref=tr); Xte = design(te, ref=tr).reindex(columns=Xtr.columns, fill_value=0.0)
    keep = [c for c in Xtr.columns if cols_filter(c)]
    w = (((tr.g - 1100) ** 2) / ((tr.g - 1100) ** 2).mean()).clip(0.05, 20).values if weighted else None
    return LogisticRegression(C=C, max_iter=3000).fit(Xtr[keep], tr.cp, sample_weight=w).predict_proba(Xte[keep])[:, 1]
strat = {
 "gap-band prior": lambda tr, te: band_prior(tr, te),
 "g bands + rF": lambda tr, te: logit(tr, te, lambda c: c.startswith("g_") or c in ("rF", "lg"), 1.0, False),
 "g + rF + night": lambda tr, te: logit(tr, te, lambda c: c.startswith("g_") or c in ("rF", "lg", "night"), 1.0, False),
 "g + rF + airline": lambda tr, te: logit(tr, te, lambda c: c.startswith(("g_", "air_")) or c in ("rF", "lg", "night"), 1.0, False),
 "g + rF + destination": lambda tr, te: logit(tr, te, lambda c: c.startswith(("g_", "ad_")) or c in ("rF", "lg", "night"), 1.0, False),
 "all (C=1)": lambda tr, te: logit(tr, te, lambda c: True, 1.0, False),
 "all (C=1, cost-weighted)": lambda tr, te: logit(tr, te, lambda c: True, 1.0, True),
 "all (C=3)": lambda tr, te: logit(tr, te, lambda c: True, 3.0, False),
}
N0 = 1150.0
res = {k: np.zeros(len(NMm)) for k in strat}
for fold in FOLDS:
    tr = NMm[~NMm.mo.isin(fold)]; te_idx = NMm.index[NMm.mo.isin(fold)]; te = NMm.loc[te_idx]
    for k, f in strat.items(): res[k][te_idx] = f(tr, te)
y, g = NMm.y.values, NMm.g.values
print("rows", len(NMm), "; SSE (1e9) with n = constant %.0f; also split by gap band" % N0)
bands = pd.cut(NMm.g, [-1e9, 3600, 7200, 10000, 14400, 20000, 1e9]).astype(str).values
tab = {}
for k, p in res.items():
    e = (p * g + (1 - p) * N0 - y) ** 2
    tab[k] = [e.sum() / 1e9] + [e[bands == b].sum() / 1e9 for b in sorted(set(bands))]
e = (np.where(NMm.cp == 1, g, N0) - y) ** 2; tab["oracle class"] = [e.sum() / 1e9] + [e[bands == b].sum() / 1e9 for b in sorted(set(bands))]
print(pd.DataFrame(tab, index=["total"] + sorted(set(bands))).T.round(3).to_string())
from sklearn.metrics import log_loss
print({k: round(log_loss(NMm.cp, np.clip(p, 1e-4, 1 - 1e-4)), 4) for k, p in res.items()})
pd.DataFrame(res).assign(MVT_ID=NMm.MVT_ID_mvt.values, y=y, g=g, cp=NMm.cp.values).to_parquet("exp9_oof.parquet")

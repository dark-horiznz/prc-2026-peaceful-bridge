"""Exp 8: by gap band, who wins on Rome no-NM rows in Jan+Jul 2025: production final / production p-mixture / dedicated model / oracle."""
import sys, numpy as np, pandas as pd
src = open("exp7_nmmissing_model.py").read().split("rows = []")[0]
exec(src)
fold = (1, 7); tr = NMm[~NMm.mo.isin(fold)]; te = NMm[NMm.mo.isin(fold)]
Xtr = design(tr, ref=tr); Xte = design(te, ref=tr).reindex(columns=Xtr.columns, fill_value=0.0)
m = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, tr.cp)
s = te.assign(p_new=m.predict_proba(Xte)[:, 1]).merge(v, left_on="MVT_ID_mvt", right_on="MVT_ID")
s["band"] = pd.cut(s.g, [-1e9, 3600, 7200, 10000, 14400, 20000, 1e9])
def e(pred): return (pred - s.y) ** 2
s["e_final"] = e(s.final); s["e_prodmix"] = e(s.p_prod * s.g + (1 - s.p_prod) * s.n); s["e_new"] = e(s.p_new * s.g + (1 - s.p_new) * s.n)
s["e_oracle"] = e(np.where(s.cp == 1, s.g, s.n)); s["e_g"] = e(s.g); s["e_n"] = e(s.n)
t = s.groupby("band", observed=True).agg(rows=("y", "size"), copy=("cp", "mean"), mean_p_prod=("p_prod", "mean"), mean_p_new=("p_new", "mean"),
    final=("e_final", lambda x: x.sum() / 1e9), prod_mix=("e_prodmix", lambda x: x.sum() / 1e9), new_mix=("e_new", lambda x: x.sum() / 1e9),
    oracle=("e_oracle", lambda x: x.sum() / 1e9), always_g=("e_g", lambda x: x.sum() / 1e9), always_n=("e_n", lambda x: x.sum() / 1e9))
print(t.round(3).to_string())
print("\nproduction final vs n on those rows (what rule does it apply?):")
print(s.groupby("band", observed=True).apply(lambda d: pd.Series({"final=g share": ((d.final - d.g).abs() < 1).mean(), "final=n share": ((d.final - d.n).abs() < 1).mean(), "mean n": d.n.mean(), "mean y|normal": d.y[d.cp == 0].mean()})).round(2).to_string())

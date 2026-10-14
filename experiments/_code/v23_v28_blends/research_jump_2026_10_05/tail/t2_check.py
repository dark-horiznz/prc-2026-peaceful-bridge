import numpy as np, pandas as pd
exec(open("t1_classmix.py").read().split("# expected squared error")[0].replace("print(", "(lambda *a, **k: None)("))
# structural classes: shift only when g > 43200; normal only when g < 30000
cnt = pd.crosstab(L.band, L.cls)
def probs(b, gv):
    c = cnt.loc[b]; pc, pn, ps = c.get("copy", 0) + 0.5, c.get("normal", 0), c.get("shift", 0)
    if gv < 30000: pn += 0.5
    else: pn = 0
    if gv > 43200: ps += 0.5
    else: ps = 0
    s = pc + pn + ps; return pc / s, pn / s, ps / s
P = np.array([probs(b, gv) for b, gv in zip(R.band, R.g)]); R["pc"], R["pn"], R["ps"] = P[:, 0], P[:, 1], P[:, 2]
YS, YN, SN = 87500.0, 1240.0, 577.0
R["opt"] = R.pc * R.g + R.pn * YN + R.ps * YS
es = lambda p: R.pc * (p - R.g) ** 2 + R.pn * ((p - YN) ** 2 + SN ** 2) + R.ps * ((p - YS) ** 2 + 400 ** 2)
R["e_v22"] = es(R.pred); R["e_opt"] = es(R.opt)
NT = 344841
t = (R.groupby("band", observed=True)[["e_v22", "e_opt"]].sum() / NT).round(0); t["n"] = R.groupby("band", observed=True).size()
print(t.to_string())
hi = R.g > 14400
print("rows g>14.4k: v22 %.0f vs opt %.0f MSE" % (R.e_v22[hi].sum() / NT, R.e_opt[hi].sum() / NT))
print(R[hi & ((R.pred - R.opt).abs() > 1000)][["MVT_ID", "FLIGHT", "g", "pred", "opt", "pc", "pn", "ps"]].round(3).to_string())
# 2025 OOF check for the 10k-20k bands: row-level Rome head p (exp13 OOF) vs band-level constant
H = pd.read_parquet("<project_root>/research_gap_2026_10_04/rome/exp13_oof.parquet")
H["nm"] = H.nm.astype(int)
h = H[(H.nm == 0) & (H.g > 10000) & (H.g <= 20000)].copy()
h["band"] = pd.cut(h.g, [10000, 14400, 20000])
for b, x in h.groupby("band", observed=True):
    sse = lambda p: ((p * x.g + (1 - p) * x.n - x.y) ** 2).sum() / 1e9
    # band constant estimated leave-one-fold-out
    pc = np.zeros(len(x))
    for f in x.fold.unique():
        m = (x.fold == f).to_numpy(); pc[m] = (x.cp[~m].sum() + 0.5) / ((~m).sum() + 1)
    print(b, "rows", len(x), "copy rate", x.cp.mean().round(3), "SSE(bn): p_log %.2f p_sse %.2f band-const %.2f n-only %.2f" % (sse(x.p_log), sse(x.p_sse), sse(pc), sse(0 * pc)))

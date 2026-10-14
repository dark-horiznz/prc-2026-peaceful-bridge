"""2025 out-of-fold comparison for Rome no-NM rows with schedule gap > 14,000 s (the 'rome_gap' hard-rule region):
copy rule (pred = g) vs band-constant hedge vs row-level Rome head p*g + (1-p)*n (exp13 OOF, 12 months).
Shift rows (y ~ +1 day) are excluded from exp13, so the comparison covers g < 43,200 s where shift is impossible."""
import numpy as np, pandas as pd
H = pd.read_parquet("<project_root>/research_gap_2026_10_04/rome/exp13_oof.parquet")
h = H[(H.nm == 0) & (H.g > 14000) & (H.g < 43200)].copy()
h["band"] = pd.cut(h.g, [14000, 20000, 25000, 30000, 43200])
def sse(p, x): return ((p - x.y) ** 2).sum() / 1e9
rows = []
for b, x in list(h.groupby("band", observed=True)) + [("ALL 14k-43.2k", h)]:
    pc = np.zeros(len(x))
    for f in x.fold.unique():
        m = (x.fold == f).to_numpy(); pc[m] = (x.cp[~m].sum() + 0.5) / ((~m).sum() + 1)
    rows.append(dict(band=str(b), n=len(x), copy_rate=x.cp.mean(), copy_rule=sse(x.g, x), band_const=sse(pc * x.g + (1 - pc) * x.n, x),
                     head_log=sse(x.p_log * x.g + (1 - x.p_log) * x.n, x), head_sse=sse(x.p_sse * x.g + (1 - x.p_sse) * x.n, x),
                     head_avg=sse(0.5 * (x.p_log + x.p_sse) * x.g + (1 - 0.5 * (x.p_log + x.p_sse)) * x.n, x), oracle=sse(np.where(x.cp == 1, x.g, x.n), x)))
print(pd.DataFrame(rows).round(3).to_string())
print(h.groupby("fold").size().to_dict())

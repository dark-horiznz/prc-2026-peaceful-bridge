"""Rome no-NM long-gap rows: class mix in 2025 (all 12 months) and the expected squared error of the current
submission vs the class-mix optimum for the ranking rows."""
import numpy as np, pandas as pd
A = pd.read_parquet("<scratch>")
D = A[(A.PHASE == "DEP") & (A.ADEP == "LIRF")].copy()
D["g"] = (D.MVT_TIME_UTC - D.SCHED_TIME_UTC).dt.total_seconds()
D["nm"] = D.LOBT_f.notna()
D["y"] = D.TAXITIME_SEC
L = D[(D.split == "train") & ~D.nm & (D.g > 10000)].copy()
L["cls"] = np.where((L.y - L.g).abs() <= 15, "copy", np.where((L.y > 85000) & (L.y < 89500), "shift", np.where(L.y <= 3600, "normal", "other")))
L["band"] = pd.cut(L.g, [10000, 14400, 20000, 25000, 30000, 43200, 50000, 60000, 70000, 90000, 2e5])
print(pd.crosstab(L.band, L.cls, margins=True))
print("normal-class label stats:", L[L.cls == "normal"].y.describe().round(0).to_dict())
print("shift-class label stats:", L[L.cls == "shift"].y.describe().round(0).to_dict())
print("other:", L[L.cls == "other"][["g", "y"]].round(0).to_string())
R = D[(D.split == "rank") & ~D.nm & (D.g > 10000)].copy()
sub = pd.read_parquet("<downloads>/peaceful-bridge_v22.parquet").rename(columns={"MVT_ID_mvt": "MVT_ID", "TAXITIME_SEC_mvt": "pred"})
R = R.merge(sub, on="MVT_ID", how="left")
R["band"] = pd.cut(R.g, [10000, 14400, 20000, 25000, 30000, 43200, 50000, 60000, 70000, 90000, 2e5])
R["pred_minus_g"] = R.pred - R.g
pd.set_option("display.width", 200)
print(R[["MVT_ID", "FLIGHT", "g", "pred", "pred_minus_g", "band"]].sort_values("g").to_string())
print(len(R), "ranking rows")

# expected squared error under band class mix (smoothed), v22 vs optimum
cnt = pd.crosstab(L.band, L.cls)
def probs(b):
    c = cnt.loc[b] if b in cnt.index else pd.Series(dtype=float)
    pc, pn, ps = c.get("copy", 0), c.get("normal", 0), c.get("shift", 0)
    s = pc + pn + ps + 1.0
    return (pc + 0.5) / s, (pn + 0.25) / s, (ps + 0.25) / s
P = np.array([probs(b) for b in R.band]); R["pc"], R["pn"], R["ps"] = P[:, 0], P[:, 1], P[:, 2]
YS, YN = 87500.0, 1240.0
R["opt"] = R.pc * R.g + R.pn * YN + R.ps * YS
es = lambda p: R.pc * (p - R.g) ** 2 + R.pn * (p - YN) ** 2 + R.ps * (p - YS) ** 2 + R.pn * 577 ** 2
R["e_v22"] = es(R.pred); R["e_opt"] = es(R.opt)
NT = 344841
g = R.groupby("band", observed=True).agg(n=("g", "size"), e_v22=("e_v22", "sum"), e_opt=("e_opt", "sum"))
g = g / [1, NT, NT]; g["n"] = g.n * 1
print((R.groupby("band", observed=True)[["e_v22", "e_opt"]].sum() / NT).round(0).assign(n=R.groupby("band", observed=True).size()).to_string())
print("TOTAL expected MSE contribution v22 %.0f vs optimum %.0f -> gain %.0f MSE (~%.2f RMSE points at 241.87)" % (
    R.e_v22.sum() / NT, R.e_opt.sum() / NT, (R.e_v22.sum() - R.e_opt.sum()) / NT, 241.8713 - np.sqrt(241.8713 ** 2 - (R.e_v22.sum() - R.e_opt.sum()) / NT)))

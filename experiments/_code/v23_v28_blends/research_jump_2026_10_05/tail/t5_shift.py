"""Copy vs +1-day shift for Rome no-NM departures with schedule gap > 43,200 s (2025, all months), leave-one-out:
copy rule, band frequencies, logistic P(shift | gap).  Then the expected effect on the 2026 rows."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
A = pd.read_parquet("<scratch>")
D = A[(A.PHASE == "DEP") & (A.ADEP == "LIRF") & A.LOBT_f.isna()].copy()
D["g"] = (D.MVT_TIME_UTC - D.SCHED_TIME_UTC).dt.total_seconds(); D["y"] = D.TAXITIME_SEC
L = D[(D.split == "train") & (D.g > 43200)].copy()
L["cls"] = np.where((L.y - L.g).abs() <= 15, "copy", np.where((L.y > 85000) & (L.y < 89500), "shift", "other"))
print(L[["g", "y", "cls"]].sort_values("g").round(0).to_string())
L = L[L.cls != "other"]; s = (L.cls == "shift").astype(int).to_numpy(); g = L.g.to_numpy(); y = L.y.to_numpy()
YS = 87500.0
def loo(fn):
    p = np.zeros(len(L))
    for i in range(len(L)):
        m = np.ones(len(L), bool); m[i] = False; p[i] = fn(g[m], s[m], g[i])
    return p
def f_const(gt, st, gi): return (st.sum() + 0.5) / (len(st) + 1)
def f_band(gt, st, gi):
    edges = [43200, 50000, 60000, 70000, 90000, 1e9]
    for a, b in zip(edges[:-1], edges[1:]):
        if a < gi <= b: m = (gt > a) & (gt <= b); return (st[m].sum() + 0.5) / (m.sum() + 1)
def f_logit(gt, st, gi, C=1.0):
    m = LogisticRegression(C=C).fit(((gt - 60000) / 10000).reshape(-1, 1), st); return m.predict_proba([[(gi - 60000) / 10000]])[0, 1]
for name, fn in [("copy", lambda a, b, c: 0.0), ("const", f_const), ("band", f_band), ("logit", f_logit), ("logit C=.3", lambda a, b, c: f_logit(a, b, c, 0.3))]:
    ps = loo(fn); pred = (1 - ps) * g + ps * YS
    print(f"{name:10s} LOO SSE {((pred - y) ** 2).sum() / 1e9:7.2f} bn   (rows {len(L)})")
lr = LogisticRegression(C=1.0).fit(((g - 60000) / 10000).reshape(-1, 1), s)
R = D[(D.split == "rank") & (D.g > 43200)].copy()
R["ps"] = lr.predict_proba(((R.g.to_numpy() - 60000) / 10000).reshape(-1, 1))[:, 1]
R["new"] = (1 - R.ps) * R.g + R.ps * YS
sub = pd.read_parquet("<downloads>/peaceful-bridge_v22.parquet").rename(columns={"MVT_ID_mvt": "MVT_ID", "TAXITIME_SEC_mvt": "v22"})
R = R.merge(sub, on="MVT_ID")
e = lambda p: (1 - R.ps) * (p - R.g) ** 2 + R.ps * (p - YS) ** 2
R["dE"] = (e(R.new) - e(R.v22)) / 344841
print(R[["MVT_ID", "FLIGHT", "g", "v22", "ps", "new", "dE"]].round(3).to_string())
print("expected MSE change %.0f" % R.dE.sum())
R[["MVT_ID", "g", "ps", "new"]].to_parquet("patch_shift.parquet")

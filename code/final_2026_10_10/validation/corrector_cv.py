"""Check that the re-implemented ADS-B/OPDI corrector (exported ab_* / op_* evidence) matches the production one in quality:
day-grouped 10-fold CV on the system's 2025 OOF frame, compared with the saved production cross-fitted correction (corr_oof).
usage: python corrector_cv.py <oof_heads.parquet> <movements.parquet> <evidence_dir>"""
import os, sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "post"))
import postlib as L
H = pd.read_parquet(sys.argv[1]); M = pd.read_parquet(sys.argv[2], columns=["MVT_ID", "PHASE", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "AOBT_3_f"])
M = M[M.PHASE == "DEP"]
AB = pd.read_parquet(sys.argv[3] + "/adsb_features.parquet"); OP = pd.read_parquet(sys.argv[3] + "/opdi_features.parquet")
D = H.copy(); mm = D[["MVT_ID"]].merge(M, on="MVT_ID", how="left")
D["g_AOBT"] = (mm.MVT_TIME_UTC - mm.AOBT_3_f).dt.total_seconds().to_numpy(); D["aobt_missing"] = mm.AOBT_3_f.isna().astype("int8").to_numpy()
D = L.attach_evidence(D, AB, OP); D = L.corr_features(D, D.nocopy.to_numpy())
ev = L.eligible(D); y = D.y.to_numpy(float); r = np.clip(y - D.nocopy.to_numpy(), -L.CLIP, L.CLIP)
corr = np.zeros(len(D)); idx = np.flatnonzero(ev); grp = D.day.to_numpy()
for k, (tr, te) in enumerate(GroupKFold(10).split(idx, groups=grp[idx])):
    m = lgb.LGBMRegressor(**{**L.BIG, "random_state": 0}).fit(D.iloc[idx[tr]][L.FE], r[idx[tr]])
    corr[idx[te]] = m.predict(D.iloc[idx[te]][L.FE]); print("fold", k, flush=True)
app = ev & ~D.apt.astype(str).isin(L.EXC_CORR).to_numpy()
mine = D.nocopy.to_numpy().copy(); mine[app] = np.maximum(mine[app] + corr[app], 0)
prod = H.corr_oof.to_numpy()
rm = lambda a, m: np.sqrt(np.mean((a[m] - y[m]) ** 2))
jj = D.mo.isin([1, 7]).to_numpy()
for nm, m in [("all OOF rows", np.ones(len(D), bool)), ("corrected rows", app), ("Jan+Jul", jj), ("corrected Jan+Jul", app & jj)]:
    print(f"{nm:20s} nocopy {rm(D.nocopy.to_numpy(), m):8.2f} | production corr {rm(prod, m):8.2f} | re-implemented corr {rm(mine, m):8.2f}")
print("RMS difference production vs re-implemented on corrected rows:", np.sqrt(np.mean((prod - mine)[app] ** 2)).round(2))

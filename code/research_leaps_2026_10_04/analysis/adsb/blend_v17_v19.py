"""Validation blend of the v17 system (old base + corrector) and the new-base system (v19 base + Kumo 0.1 + corrector)."""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, prep_validation
from v17_lib import BIG
S = sys.argv[1]
A = pd.read_parquet(S + "/adsb_full/v17cfg_val.parquet")[["MVT_ID", "new", "y", "day"]].rename(columns={"new": "p17"})
D, E, elig = prep_validation(S + "/adsb_full/features_425.parquet", S + "/v19run/prc2026/outputs/validation_oof.parquet", 0.1)
oof = np.zeros(len(E))
for tr, te in GroupKFold(10).split(E, groups=E.day):
    oof[te] = lgb.LGBMRegressor(**BIG).fit(E.iloc[tr][FEATS_STP], E.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(E.iloc[te][FEATS_STP])
ok = ~E.apt.astype(str).isin(["LFPG", "LTFM"]).to_numpy()
p19 = D.pred.to_numpy().copy(); idx = np.flatnonzero(elig)[ok]; p19[idx] = np.maximum(E.pred.to_numpy()[ok] + oof[ok], 0)
M = A.merge(pd.DataFrame({"MVT_ID": D.MVT_ID, "p19": p19}), on="MVT_ID")
y = M.y.to_numpy(); jan = M.day.str[5:7].eq("01").to_numpy()
for w in np.arange(0, 1.01, 0.1):
    p = (1 - w) * M.p17 + w * M.p19; e = (p - y) ** 2
    print(f"w19={w:.1f}: all {np.sqrt(e.mean()):.2f} | Jan {np.sqrt(e[jan].mean()):.2f} | Jul {np.sqrt(e[~jan].mean()):.2f}")

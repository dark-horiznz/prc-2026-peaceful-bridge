"""LIRF: does ADS-B evidence predict which delayed flights get a schedule-copy label, beyond the base detector p?"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
from corrector_cfg import prep_validation, FEATS_STP
D, E, elig = prep_validation(sys.argv[1])
L = E[(E.apt.astype(str) == "LIRF") & (E.g_SCHED > 900)].reset_index(drop=True)
L["copy"] = ((L.y - L.g_SCHED).abs() <= 10).astype(int)
print(f"LIRF delayed rows with ADS-B: {len(L):,}, copy rate {L['copy'].mean():.3f}")
base_f = ["p", "g_SCHED", "g_AOBT", "aobt_missing"]
adsb_f = [f for f in FEATS_STP if f not in ("pred", "p", "d_n", "g_AOBT", "aobt_missing")] + ["stand_lat", "stand_lon", "first_lat", "first_lon"]
print("AUC of base p alone:", round(roc_auc_score(L["copy"], L.p), 4), "| log-loss:", round(log_loss(L["copy"], L.p.clip(1e-4, 1 - 1e-4)), 4))
for name, feats in [("base fields", base_f), ("base fields + ADS-B", base_f + adsb_f)]:
    oof = np.zeros(len(L))
    for tr, te in GroupKFold(10).split(L, groups=L.day):
        m = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=50, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, verbose=-1).fit(L.iloc[tr][feats], L["copy"].iloc[tr])
        oof[te] = m.predict_proba(L.iloc[te][feats])[:, 1]
    print(f"{name:22s} CV AUC {roc_auc_score(L['copy'], oof):.4f} | log-loss {log_loss(L['copy'], oof.clip(1e-4, 1 - 1e-4)):.4f}")

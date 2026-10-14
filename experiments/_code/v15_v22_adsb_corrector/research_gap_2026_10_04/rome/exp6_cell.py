"""Exp 6: inside the hard cell (NM-missing, flight usually NM-linked rF>0.9, gap 3600-25000 s): what separates copy from normal?"""
import numpy as np, pandas as pd, glob, re
from sklearn.metrics import roc_auc_score
exec(open("exp4_nmmissing.py").read().split("M = L[(L.nm == 0)")[0])
C = L[(L.nm == 0) & (L.g > 3600) & (L.g <= 25000) & (L.rF > 0.9) & (L.y < 85000)].copy()
print("cell rows", len(C), "copy rate %.3f" % C.cp.mean())
for c in ["g", "rF", "sched_hour", "T_hour", "dow", "month", "stand_n", "flen", "dupcs", "wide", "rwy25"]:
    d = C[[c, "cp"]].dropna(); print(f"{c:12s} AUC {roc_auc_score(d.cp, d[c]):.3f}")
for c in ["ades1", "ades2"]:
    t = C.groupby(c).cp.agg(["size", "mean"]); t = t[t["size"] >= 12].sort_values("mean"); print("\n", c); print(t.round(2).T.to_string())
t = C.groupby(C.AIRCRAFT_TYPE_mvt.astype(str)).cp.agg(["size", "mean"]); t = t[t["size"] >= 15].sort_values("mean"); print("\naircraft type"); print(t.round(2).T.to_string())
C["op"] = C.F.str[:3]; t = C.groupby("op").cp.agg(["size", "mean"]); t = t[t["size"] >= 12].sort_values("mean"); print("\nairline prefix (first 3 chars of flight)"); print(t.round(2).T.to_string())
C["g_h"] = (C.g / 3600).round(0); print("\ngap hours:"); print(C.groupby("g_h").cp.agg(["size", "mean"]).round(2).T.to_string())

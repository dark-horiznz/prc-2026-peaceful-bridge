"""Exp 1: how good is the production copy detector p on Rome, and how much SSE is at stake in p alone?
Isolates classification: mixture = p*g + (1-p)*n using the production normal branch n on Jan+Jul 2025 LIRF rows."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, log_loss
VAL = sys.argv[1]                     # base_round3_val.parquet
RAW = "<scratch>"
v = pd.read_parquet(VAL)
v = v[v.apt == "LIRF"].copy()
raw = pd.concat([pd.read_parquet(RAW + f"training_2025-0{m}-01_2025-0{m+1}-01.parquet",
      columns=["MVT_ID_mvt", "MVT_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt", "BLOCK_TIME_UTC_mvt", "AOBT_3_flt", "LOBT_flt"]) for m in (1, 7)])
v = v.merge(raw, left_on="MVT_ID", right_on="MVT_ID_mvt")
v["g"] = (v.MVT_TIME_UTC_mvt - v.SCHED_TIME_UTC_mvt).dt.total_seconds()
v["bs"] = (v.BLOCK_TIME_UTC_mvt - v.SCHED_TIME_UTC_mvt).dt.total_seconds()
v["cp"] = (v.bs.abs() <= 6).astype(int)
v["mat"] = (v.g - v.n).abs() > 600
N = len(v)
def sse(pred): return ((pred - v.y) ** 2).sum()
print("LIRF val rows", N, " copy rate %.3f, material copies %d" % (v.cp.mean(), (v.cp.astype(bool) & v.mat).sum()))
print("SSE (1e9): final %.2f | mixture p*g+(1-p)n %.2f | n only %.2f | g only %.2f" % (sse(v.final) / 1e9, sse(v.p * v.g + (1 - v.p) * v.n) / 1e9, sse(v.n) / 1e9, sse(v.g) / 1e9))
oracle = np.where(v.cp == 1, v.g, v.n)
print("oracle class (copy->g else n): SSE %.2f  -> removes %.0f%% of final" % (sse(oracle) / 1e9, 100 * (1 - sse(oracle) / sse(v.final))))
nm = v.AOBT_3_flt.isna()
for name, msk in [("NM present", ~nm), ("NM missing", nm)]:
    s = v[msk]
    print(name, len(s), "AUC p %.3f" % roc_auc_score(s.cp, s.p), "logloss %.4f" % log_loss(s.cp, s.p.clip(1e-4, 1 - 1e-4)),
          "| SSE final %.2f oracle %.2f" % (((s.final - s.y) ** 2).sum() / 1e9, ((np.where(s.cp == 1, s.g, s.n) - s.y) ** 2).sum() / 1e9))
print("---- excluding the 6 shift rows (y>85000) ----")
w = v[v.y < 85000]
def s2(pred): return ((pred - w.y) ** 2).sum() / 1e9
print("rows", len(w), "SSE final %.2f | mixture p,n %.2f | oracle class %.2f | n only %.2f" % (
    s2(w.final), s2(w.p * w.g + (1 - w.p) * w.n), s2(np.where(w.cp == 1, w.g, w.n)), s2(w.n)))
for name, msk in [("NM present", w.AOBT_3_flt.notna()), ("NM missing", w.AOBT_3_flt.isna())]:
    s = w[msk]
    print(name, len(s), "SSE final %.2f mixture %.2f oracle %.2f" % (((s.final - s.y) ** 2).sum() / 1e9, ((s.p * s.g + (1 - s.p) * s.n - s.y) ** 2).sum() / 1e9, ((np.where(s.cp == 1, s.g, s.n) - s.y) ** 2).sum() / 1e9))
# where does the oracle residual come from? (normal branch noise on non-copy rows, copy jitter)
nc = w[w.cp == 0]
print("non-copy rows: n RMSE %.0f ; copy rows: g RMSE %.1f" % (np.sqrt(((nc.n - nc.y) ** 2).mean()), np.sqrt(((w[w.cp == 1].g - w[w.cp == 1].y) ** 2).mean())))

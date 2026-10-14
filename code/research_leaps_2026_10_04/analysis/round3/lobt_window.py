"""LOBT window (data-construction property): every 2025 departure with an NM LOBT has |BLOCK - LOBT| <= 3606 s
(2,062,577 of 2,062,577; max exactly 3606).  So for those rows  T - LOBT - 3606 <= label <= T - LOBT + 3606, and a
schedule copy (BLOCK = SCHED) is impossible when |SCHED - LOBT| > 3606.

usage: python lobt_window.py <features_425.parquet>
Scores on the v17-config validation (Jan+Jul 2025, day-grouped corrector OOF):
  (1) clip the final prediction into the window;
  (2) also drop the schedule-copy term (p -> 0) where the copy is impossible, then clip.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adsb"))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, prep_validation
from v17_lib import BIG

W = 3606.0
CACHE = "<scratch>"
D, E, elig = prep_validation(sys.argv[1])
A = pd.read_parquet(CACHE, columns=["MVT_ID", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC"])
D = D.merge(A, on="MVT_ID", how="left")
gL = (D.MVT_TIME_UTC - D.LOBT_f).dt.total_seconds().to_numpy()
s_out = ((D.SCHED_TIME_UTC - D.LOBT_f).dt.total_seconds().abs() > W).to_numpy()   # copy impossible (NaN -> False)
y = D.y.to_numpy(); p0 = D.pred.to_numpy(); N = len(D); jan = D.mo.to_numpy() == 1
apt = D.apt.astype(str).to_numpy(); EXC = np.isin(apt, ["LFPG", "LTFM"])


def corrected(base_pred):
    """v17 corrector refitted on residuals of `base_pred` (day-grouped OOF), applied like v17."""
    F = D[elig].reset_index(drop=True).copy(); F["pred"] = base_pred[elig]
    for k in ["taxi_left", "taxi_at_stand", "taxi_first", "turn_min"]:
        F["d_" + k] = F[k] - F.pred
    F["d_taxi_left_st"] = F.taxi_left_st - F.pred; F["d_taxi_at_st"] = F.taxi_at_st - F.pred; F["d_n"] = F.n - F.pred
    F["r"] = F.y - F.pred
    oof = np.zeros(len(F))
    for tr, te in GroupKFold(10).split(F, groups=F.day):
        oof[te] = lgb.LGBMRegressor(**BIG).fit(F.iloc[tr][FEATS_STP], F.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(F.iloc[te][FEATS_STP])
    new = base_pred.copy(); ok = ~EXC[elig]; idx = np.flatnonzero(elig)[ok]
    new[idx] = np.maximum(F.pred.to_numpy()[ok] + oof[ok], 0)
    return new


def clip(pred):
    lo = np.maximum(gL - W, 0); hi = gL + W
    return np.where(np.isnan(gL), pred, np.clip(pred, lo, hi))


def show(pred, tag):
    e = (pred - y) ** 2
    print(f"{tag:58s} all {np.sqrt(e.mean()):.2f} | Jan {np.sqrt(e[jan].mean()):.2f} | Jul {np.sqrt(e[~jan].mean()):.2f}", flush=True)
    return e


v17 = corrected(p0)
e17 = show(v17, "v17 config")
show(clip(v17), "(1) v17 + clip to the LOBT window")
# (2) copy term removed where impossible (not on hard-override rows), corrector refitted on the new base
nocopy = p0.copy(); m = s_out & ~D.override.to_numpy() & (D.p.to_numpy() > 0)
nocopy[m] = np.maximum(D.n.to_numpy()[m], 0)
print(f"rows where the copy term is impossible and p > 0: {m.sum():,} (mean p {D.p.to_numpy()[m].mean():.4f}); "
      f"of those with a true copy (is_fill): {int(D.is_fill.to_numpy()[m].sum())}")
show(nocopy, "(2a) base with copy term removed (no corrector)")
v2 = corrected(nocopy)
show(v2, "(2b) + corrector refitted")
e2 = show(clip(v2), "(2c) + clip to the LOBT window")
d = e17 - e2
print("gain by airport (SSE bn):", pd.Series(d).groupby(apt).sum().div(1e9).round(3).to_dict())
print("gain from rows with y > 7200:", round(d[y > 7200].sum() / 1e9, 3), "bn of", round(d.sum() / 1e9, 3))

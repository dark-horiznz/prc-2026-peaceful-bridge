"""Shared pieces for v17: stage-2 corrector (+ stage-1 estimate) and the neighbour second pass."""
import numpy as np
import pandas as pd
from corrector_cfg import FEATS_STP, PARAMS, prep_validation

BIG = dict(PARAMS, n_estimators=1500, learning_rate=0.02, num_leaves=63, min_child_samples=200)
FEATS1 = FEATS_STP + ["d_s1"]
NB = ["nb_corr_1200", "nb_n_1200", "nb_corr_3600", "nb_n_3600"]
BASE2 = ["pred", "p", "d_n", "g_AOBT", "aobt_missing", "corr"]
CACHE = "<scratch>"


def add_s1(F, s1):
    m = s1.set_index("MVT_ID").s1
    F["s1"] = F.MVT_ID.map(m)
    F["d_s1"] = F.s1 - F.pred
    return F


def load_validation(feat_path, s1_path):
    D, E, elig = prep_validation(feat_path)
    s1 = pd.read_parquet(s1_path)
    return add_s1(D, s1), add_s1(E, s1), elig


def takeoff_ts(F):
    A = pd.read_parquet(CACHE, columns=["MVT_ID", "MVT_TIME_UTC"])
    t = A.set_index("MVT_ID").MVT_TIME_UTC
    return (F.MVT_ID.map(t) - pd.Timestamp("1970-01-01")).dt.total_seconds()


def nb_feats(F, corr, W):
    """Mean / count of other departures' corrections within +-W s at the same airport (self excluded).
    `corr` is NaN for rows without a correction.  Uses predictions only, so it exists at test time."""
    m = np.full(len(F), np.nan); n = np.zeros(len(F))
    t_all = F["t"].to_numpy(); apt = F.apt.astype(str).to_numpy(); cv_all = np.asarray(corr, float)
    for ap in np.unique(apt):
        ix = np.flatnonzero(apt == ap)
        o = ix[np.argsort(t_all[ix])]
        t = t_all[o]; cv = cv_all[o]; has = ~np.isnan(cv)
        cs = np.concatenate([[0], np.cumsum(np.where(has, cv, 0))]); cn = np.concatenate([[0], np.cumsum(has)])
        lo = np.searchsorted(t, t - W, "left"); hi = np.searchsorted(t, t + W, "right")
        s = cs[hi] - cs[lo] - np.where(has, cv, 0); k = cn[hi] - cn[lo] - has
        m[o] = np.where(k > 0, s / np.maximum(k, 1), np.nan); n[o] = k
    return m, n


def add_nb(F, corr):
    for W in (1200, 3600):
        F[f"nb_corr_{W}"], F[f"nb_n_{W}"] = nb_feats(F, corr, W)
    return F

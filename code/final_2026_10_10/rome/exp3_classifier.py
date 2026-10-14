"""Exp 3: dedicated Rome copy classifier, production-like features vs + flight-level label-free / target-encoded features.
Month-pair folds (Jan+Jul held out is the production validation). TE features for a held-out month use only training months;
for training rows they use training months minus their own month."""
import os, sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
FE = os.environ["PRC_V10_WORK"] + "/feats.parquet"
AL = os.environ["PRC_V10_WORK"] + "/all.parquet"
F = pd.read_parquet(FE); F = F[F.apt == "LIRF"].copy()
A = pd.read_parquet(AL, columns=["MVT_ID", "PHASE", "FLIGHT", "BLOCK_TIME_UTC", "SCHED_TIME_UTC", "MVT_TIME_UTC", "ADEP", "AIRCRAFT_OPERATOR_f"])
A = A[(A.PHASE == "DEP") & (A.ADEP == "LIRF")]
X = F.merge(A[["MVT_ID", "FLIGHT", "BLOCK_TIME_UTC", "SCHED_TIME_UTC", "MVT_TIME_UTC", "AIRCRAFT_OPERATOR_f"]], on="MVT_ID", how="left")
X["bs"] = (X.BLOCK_TIME_UTC - X.SCHED_TIME_UTC).dt.total_seconds()
X["cp"] = (X.bs.abs() <= 6).astype(int)
X["nm"] = X.aobt_missing.eq(0).astype(int)
X["Fl"] = X.FLIGHT.astype(str)
X["Op"] = X.AIRCRAFT_OPERATOR_f.astype(str)
X["mo"] = X.period.astype(int) % 100
X["lbl"] = X.split.eq("train") & X.y.notna()
base = [c for c in F.columns if c not in ["MVT_ID", "split", "period", "y", "apt"]]
for c in base:
    if c.startswith("c_"): X[c] = X[c].astype("category")
FOLDS = [(1, 7), (2, 8), (3, 9), (4, 10), (5, 11), (6, 12)]

def te_block(df, tr_mask, key, prefix):
    """flight-level aggregates from rows in tr_mask (training months): nm link rate, copy rate (labelled rows only), delay propensity"""
    s = df[tr_mask]
    agg = s.groupby(key).agg(n=("nm", "size"), nm=("nm", "sum"), delayed=("g_SCHED", lambda v: (v > 3600).sum()))
    cpa = s[s.lbl].groupby(key).agg(cn=("cp", "size"), cs=("cp", "sum"))
    return agg.join(cpa, how="left").fillna(0)

def add_te(df, train_months, key="Fl", prefix="f"):
    """returns DataFrame of new columns aligned to df index"""
    out = pd.DataFrame(index=df.index, columns=[f"{prefix}_nmrate", f"{prefix}_cprate", f"{prefix}_n", f"{prefix}_delayed"], dtype=float)
    trm = df.mo.isin(train_months) & df.lbl
    tot = te_block(df, trm, key, prefix)
    # rows not in training months: stats from all training months
    for mset, rows in [(None, ~df.mo.isin(train_months))] + [(m, df.mo.eq(m) & df.mo.isin(train_months)) for m in train_months]:
        if not rows.any(): continue
        t = tot if mset is None else tot.sub(te_block(df, trm & df.mo.eq(mset), key, prefix), fill_value=0)
        k = df.loc[rows, key]
        n = k.map(t.n).fillna(0); nm = k.map(t.nm).fillna(0); cn = k.map(t.cn).fillna(0); cs = k.map(t.cs).fillna(0); dl = k.map(t.delayed).fillna(0)
        out.loc[rows, f"{prefix}_nmrate"] = ((nm + 0.9 * 3) / (n + 3)).values
        out.loc[rows, f"{prefix}_cprate"] = ((cs + 0.15 * 3) / (cn + 3)).values
        out.loc[rows, f"{prefix}_n"] = n.values
        out.loc[rows, f"{prefix}_delayed"] = ((dl + 0.3 * 3) / (n + 3)).values
    return out

P = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=8, seed=1)
res = {}
for fold in FOLDS:
    trm = [m for m in range(1, 13) if m not in fold]
    new = pd.concat([add_te(X, trm, "Fl", "f"), add_te(X, trm, "Op", "o")], axis=1)
    D = pd.concat([X, new], axis=1)
    tr = D[D.lbl & D.mo.isin(trm)]; te = D[D.lbl & D.mo.isin(fold)]
    for tag, feats in [("base", base), ("base+flight/operator TE", base + list(new.columns))]:
        m = lgb.train(P, lgb.Dataset(tr[feats], tr.cp), 600, valid_sets=[lgb.Dataset(te[feats], te.cp)], callbacks=[lgb.early_stopping(60, verbose=False)])
        p = m.predict(te[feats], num_iteration=m.best_iteration)
        for sub, msk in [("all", np.ones(len(te), bool)), ("NM missing", te.nm.eq(0).values), ("NM missing & gap>3600", (te.nm.eq(0) & (te.g_SCHED > 3600)).values), ("gap>1800", (te.g_SCHED > 1800).values)]:
            res.setdefault((tag, sub), []).append((roc_auc_score(te.cp[msk], p[msk]), log_loss(te.cp[msk], np.clip(p[msk], 1e-4, 1 - 1e-4)), msk.sum()))
    print("fold", fold, "done", flush=True)
print("\ncopy classifier on Rome departures; mean over 6 month-pair folds")
for k, v in res.items():
    a = np.array(v); print(f"{k[0]:28s} {k[1]:24s} AUC {a[:,0].mean():.4f}  logloss {a[:,1].mean():.4f}  rows/fold {a[:,2].mean():.0f}")

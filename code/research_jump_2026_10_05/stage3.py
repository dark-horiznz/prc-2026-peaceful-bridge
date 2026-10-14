"""Stage 3: residual model on top of a post_v23.py result, with label-free context feature blocks found by the Codex
residual study (codex_residuals/feature_table_*.parquet: runway order/queue, same-stand arrivals, NM-time gaps).
Cross-fitted by month-pair fold (train on the other folds' months, score the held-out pair) = honest across months.

usage: python stage3.py <post_dir> <tag> [--blocks rwq,arr,nm] [--cv fold|day] [--write]
--write: fit on all OOF rows and write <post_dir>/rank_<tag>s3.parquet / val_<tag>s3.parquet (usable by assemble_v23.py as tag <tag>s3).
"""
import os, sys, argparse, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from testmix import score as tm
ap = argparse.ArgumentParser(); ap.add_argument("post_dir"); ap.add_argument("tag")
ap.add_argument("--blocks", default="rwq,arr,nm"); ap.add_argument("--cv", default="fold"); ap.add_argument("--write", action="store_true")
ap.add_argument("--shrink", type=float, default=1.0); ap.add_argument("--apts", default="LTFM,EGLL,LFPG")
args = ap.parse_args()
CR = HERE + "/codex_residuals/"
BLK = {"rwq": "feature_table_runway_order_queue.parquet", "arr": "feature_table_arrival_turn.parquet", "nm": "feature_table_time_nm.parquet"}
DROP = {"dep_month", "dep_dow"}          # calendar features would only learn month/weekday levels
V = pd.read_parquet(f"{args.post_dir}/val_{args.tag}.parquet")
R = pd.read_parquet(f"{args.post_dir}/rank_{args.tag}.parquet")
feats = []
for b in args.blocks.split(","):
    if not b: continue
    t = pd.read_parquet(CR + BLK[b]); cols = [c for c in t.columns if c != "MVT_ID" and c not in DROP]
    V = V.merge(t[["MVT_ID"] + cols], on="MVT_ID", how="left"); R = R.merge(t[["MVT_ID"] + cols], on="MVT_ID", how="left"); feats += cols
A = pd.read_parquet("<scratch>", columns=["MVT_ID", "ADEP"])
for F in (V, R):
    F["apt_c"] = pd.Categorical(F.merge(A, on="MVT_ID", how="left").ADEP.astype(str).to_numpy(), categories=sorted(A.ADEP.dropna().astype(str).unique()))
    F["pf"] = F["final"] if "final" in F else F["pred"]
base = ["pf", "p", "n", "apt_c"]
X = base + feats
y = V.y.to_numpy(); pf = V.pf.to_numpy(); jj = V.mo.isin([1, 7]).to_numpy()
r = np.clip(y - pf, -1800, 1800)
P = dict(n_estimators=800, learning_rate=0.03, num_leaves=63, min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10, verbose=-1, n_jobs=6)
groups = V.fold.to_numpy() if args.cv == "fold" else V.day.to_numpy()
k = len(np.unique(groups)) if args.cv == "fold" else 10
ok = ~V.override.to_numpy().astype(bool)
def cv(cols):
    oof = np.zeros(len(V)); idx = np.flatnonzero(ok)
    for tr, te in GroupKFold(k).split(idx, groups=groups[idx]):
        m = lgb.LGBMRegressor(**P).fit(V.iloc[idx[tr]][cols], r[idx[tr]]); oof[idx[te]] = m.predict(V.iloc[idx[te]][cols])
    return oof
def report(tag, new):
    e0 = (pf - y) ** 2; e1 = (new - y) ** 2; o = y <= 7200
    s = f"{tag:34s} Jan+Jul {np.sqrt(e0[jj].mean()):.2f}->{np.sqrt(e1[jj].mean()):.2f} | all {np.sqrt(e0.mean()):.2f}->{np.sqrt(e1.mean()):.2f}"
    t0 = tm(V.assign(f=pf), "f")["est_rmse"]; t1 = tm(V.assign(f=new), "f")["est_rmse"]
    by = pd.DataFrame({"a": V.apt_c.astype(str), "d": (e1 - e0)})[o].groupby("a").d.sum() / pd.Series(e0[o]).groupby(V.apt_c.astype(str).to_numpy()[o]).sum() * 100
    print(s + f" | 2026-mix ord {t0:.2f}->{t1:.2f} | ord dMSE% by apt {by.round(1).to_dict()}", flush=True)
APTS = set(args.apts.split(",")) if args.apts else None
selv = np.ones(len(V), bool) if APTS is None else V.apt_c.astype(str).isin(APTS).to_numpy()
ctrl = cv(base); report("control (pf, p, n, airport)", np.maximum(pf + args.shrink * ctrl, 0))
full = cv(X); report(f"+ blocks {args.blocks} (all airports)", np.maximum(pf + args.shrink * full, 0))
full = np.where(selv, full, 0.0); report(f"+ blocks {args.blocks} only {args.apts}", np.maximum(pf + args.shrink * full, 0))
if args.write:
    m = lgb.LGBMRegressor(**P).fit(V[ok][X], r[ok])
    selr = np.ones(len(R), bool) if APTS is None else R.apt_c.astype(str).isin(APTS).to_numpy()
    R["pred_s3"] = np.where(R.override.to_numpy().astype(bool) | ~selr, R.pred, np.maximum(R.pred + args.shrink * m.predict(R[X]), 0))
    R[["MVT_ID", "pred_s3"]].rename(columns={"pred_s3": "pred"}).to_parquet(f"{args.post_dir}/rank_{args.tag}s3.parquet", index=False)
    V.assign(final=np.maximum(pf + args.shrink * full, 0), apt=V.apt_c.astype(str))[["MVT_ID", "y", "mo", "fold", "apt", "final"]].to_parquet(f"{args.post_dir}/val_{args.tag}s3.parquet", index=False)
    print("wrote stage-3 files")

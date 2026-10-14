"""Experiment: trajectory residual corrector. LightGBM on (227 base + 33 trajectory features + pipeline p, n, sys) with target
y - sys (the final pipeline's out-of-fold error), fitted without the held-out pair; compared with the candidate patch.
usage: python traj_resid_fold.py <pair e.g. 2-6> <embedding.npy of that pair> <candidates.parquet of that pair>"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb

TL = Path(__file__).resolve().parents[2] / "research_goal220_2026_10_07" / "trajectory_learning"; FZ = TL.parent / "data"
sys.path.insert(0, str(TL))
import cnn_screen as CS  # noqa: E402
key, emb_path, cand_path = sys.argv[1:4]; pair = [int(x) for x in key.split("-")]
protocol, m, v, loc, y, good, usable, h = CS.load()
PW = Path("<work_root>")
P = pd.read_parquet(PW / "F_val_prestack.parquet"); C = pd.read_parquet(PW / "stack_jj/cv_oof.parquet")
H = pd.read_parquet(FZ / "frozen_validation/F_heads.parquet", columns=["MVT_ID", "p", "n", "override"])
D = P.merge(C, on="MVT_ID").merge(H, on="MVT_ID")
pred = D.final.to_numpy(); mv = (D.apt != "LIRF").to_numpy() & (pred <= 3000)
s = pred.copy(); s[mv] = np.maximum(pred[mv] + 0.5 * D["corr"].to_numpy()[mv], 0); D["sys"] = s
S = D.set_index("MVT_ID").reindex(m.MVT_ID)
sysv, pv, nv, ov = S.sys.to_numpy(), S.p.to_numpy(), S.n.to_numpy(), S.override.fillna(True).astype(bool).to_numpy()
dom = (pv <= 0.2) & (nv <= 3000) & (sysv <= 3000) & ~ov & usable
outer = ~m.month.isin(pair).to_numpy()
meta = json.loads((TL / "context_meta.json").read_text()); cols = meta["columns"]; catidx = [cols.index(c) for c in meta["categorical"]]
base = np.load(TL / "context_train.npy", mmap_mode="r"); emb = np.load(emb_path, mmap_mode="r")
mk = lambda r: np.concatenate([np.asarray(base[r], dtype="float32"), np.asarray(emb[r]), np.stack([pv[r], nv[r], sysv[r]], 1).astype("float32")], axis=1)
tr = np.flatnonzero(good & dom & outer); te = np.flatnonzero(dom & ~outer)
P_ = json.loads((TL / "strong_protocol.json").read_text())["params"].copy(); P_.update(n_estimators=1400, n_jobs=8, verbosity=-1, force_col_wise=True)
t0 = time.time(); mdl = lgb.LGBMRegressor(**P_).fit(mk(tr), np.clip(y[tr] - sysv[tr], -1800, 1800), categorical_feature=catidx)
r = mdl.predict(mk(te)); print(f"fit {len(tr):,} rows in {time.time() - t0:.0f}s; held-out domain rows {len(te):,}", flush=True)
# score on all rows of the held-out months
d = D[D.mo.isin(pair)].merge(pd.read_parquet(cand_path)[["MVT_ID", "candidate"]], on="MVT_ID", how="left")
d = d.merge(pd.DataFrame({"MVT_ID": m.MVT_ID.to_numpy()[te], "resid": r}), on="MVT_ID", how="left")
yy = d.y.to_numpy(float); b = d.sys.to_numpy(); c = d.candidate.to_numpy(); p = d.p.to_numpy(); n = d.n.to_numpy(); rr = d.resid.to_numpy()
el = np.isfinite(c) & (p <= .2) & (n <= 3000) & (b <= 3000) & ~d.override.to_numpy(bool); e0 = (b - yy) ** 2
def show(name, new):
    e1 = (np.maximum(new, 0) - yy) ** 2
    print(f"{key} {name:28s} RMSE {np.sqrt(e0.mean()):.3f} -> {np.sqrt(e1.mean()):.3f} ({np.sqrt(e1.mean()) - np.sqrt(e0.mean()):+.3f}) by month "
          + str({mo: round(np.sqrt(e1[(d.mo == mo).to_numpy()].mean()) - np.sqrt(e0[(d.mo == mo).to_numpy()].mean()), 3) for mo in pair}))
patch = np.where(el, 0.3 * (1 - p) * np.clip(np.nan_to_num(c) - n, -900, 900), 0)
show("candidate patch w0.3", b + patch)
for w in [0.3, 0.5, 0.7, 1.0]:
    show(f"residual corrector w{w}", b + np.where(el & np.isfinite(rr), w * np.clip(np.nan_to_num(rr), -900, 900), 0))
    show(f"patch + residual w{w}", b + patch + np.where(el & np.isfinite(rr), w * np.clip(np.nan_to_num(rr), -900, 900), 0))

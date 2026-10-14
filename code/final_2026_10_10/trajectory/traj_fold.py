"""Held-out month-pair validation of the trajectory head (same recipe as traj_final.py, fitted without the pair's 2025 months),
scored on the final pipeline's 2025 out-of-fold prediction (system F after the stacker).
usage: python traj_fold.py <out_dir> <m1,m2> cnn|lgb|score
"""
import json, os, sys, time, gc
from pathlib import Path
import numpy as np, pandas as pd

TL = Path(__file__).resolve().parents[2] / "research_goal220_2026_10_07" / "trajectory_learning"
FZ = TL.parent / "data"
sys.path.insert(0, str(TL))
import cnn_screen as CS  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
pair = [int(x) for x in sys.argv[2].split(",")]; stage = sys.argv[3]
SEED_OFF = int(os.environ.get("PRC_TRAJ_SEED", "0"))   # extra seeds of the CNN and LightGBM (seed-averaging check)
MAXROWS = int(os.environ.get("PRC_TRAJ_MAXROWS", "0"))   # CNN training-row cap override (default: protocol, 400,000)
key = "-".join(map(str, pair)) + (f"_s{SEED_OFF}" if SEED_OFF else "") + (f"_r{MAXROWS // 1000}k" if MAXROWS else "")
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
protocol, m, v, loc, y, good, usable, h = CS.load()
outer = ~m.month.isin(pair).to_numpy(); held = np.flatnonzero(usable & ~outer)

if stage == "cnn":
    import torch
    torch.set_num_threads(4); device = torch.device("mps" if torch.backends.mps.is_available() else "cpu"); cfg = dict(protocol["cnn"]); cfg["seed"] += SEED_OFF
    if MAXROWS:
        cfg["maximum_train_rows"] = MAXROWS
    seq = np.load(TL / "sequences_train.npy", mmap_mode="r")
    apt = pd.Categorical(m.apt, categories=sorted(m.apt.unique())).codes.astype("int64"); dom = pd.to_datetime(m.day).dt.day.to_numpy()
    T = lambda r: (torch.from_numpy(np.asarray(seq[r], dtype="float32")).to(device), torch.from_numpy(apt[r]).to(device))

    def fit(rows, epochs, val=None):
        torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"]); model = CS.make_model().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]); hist = []
        for e in range(1, epochs + 1):
            model.train(); perm = rng.permutation(rows)
            for s in range(0, len(perm), cfg["batch_size"]):
                r = perm[s:s + cfg["batch_size"]]; x, a = T(r); target = torch.from_numpy((y[r] / 600).astype("float32")).to(device)
                opt.zero_grad(set_to_none=True); p, _ = model(x, a); loss = ((p - target) ** 2).mean(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3); opt.step()
            if val is not None:
                model.eval(); vs = 0.0
                with torch.no_grad():
                    for s in range(0, len(val), 2048):
                        r = val[s:s + 2048]; p, _ = model(*T(r)); vs += float(np.sum((y[r] - np.clip(p.cpu().numpy() * 600, 0, 7200)) ** 2))
                hist.append(vs / len(val)); log(f"inner epoch {e}: RMSE {np.sqrt(hist[-1]):.1f}")
        return model, hist

    _, hist = fit(CS.sample(good & outer & (dom < 26), h, cfg["maximum_train_rows"]), cfg["max_epochs"], CS.sample(good & outer & (dom >= 26), h, 60000))
    ep = int(np.argmin(hist)) + 1; log(f"epochs {ep}")
    model, _ = fit(CS.sample(good & outer, h, cfg["maximum_train_rows"]), ep); model.eval()
    emb = np.full((len(m), 33), np.nan, dtype="float32"); rows = np.flatnonzero(usable)
    with torch.no_grad():
        for s in range(0, len(rows), 2048):
            r = rows[s:s + 2048]; p, z = model(*T(r)); emb[r, :32] = z.cpu().numpy(); emb[r, 32] = np.clip(p.cpu().numpy() * 600, 0, 7200)
    np.save(OUT / f"embedding_{key}.npy", emb); log("encoded")

if stage == "lgb":
    import lightgbm as lgb
    P = json.loads((TL / "strong_protocol.json").read_text())["params"].copy(); P.update(n_estimators=1400, n_jobs=8, verbosity=-1, force_col_wise=True); P["random_state"] += SEED_OFF
    meta = json.loads((TL / "context_meta.json").read_text()); cols = meta["columns"]; catidx = [cols.index(c) for c in meta["categorical"]]
    base = np.load(TL / "context_train.npy", mmap_mode="r"); emb = np.load(OUT / f"embedding_{key}.npy", mmap_mode="r")
    mk = lambda r: np.concatenate([np.asarray(base[r], dtype="float32"), np.asarray(emb[r])], axis=1)
    tr = np.flatnonzero(good & outer); log(f"fit {len(tr):,} rows")
    mdl = lgb.LGBMRegressor(**P).fit(mk(tr), y[tr], categorical_feature=catidx)
    pd.DataFrame({"MVT_ID": m.MVT_ID.to_numpy()[held], "candidate": mdl.predict(mk(held))}).to_parquet(OUT / f"cand_{key}.parquet", index=False)
    log("wrote candidates")

if stage == "score":
    PW = Path("<work_root>")
    Pv = pd.read_parquet(PW / "F_val_prestack.parquet"); C = pd.read_parquet(PW / "stack_jj/cv_oof.parquet")
    H = pd.read_parquet(FZ / "frozen_validation/F_heads.parquet", columns=["MVT_ID", "p", "n", "override"])
    D = Pv.merge(C, on="MVT_ID").merge(H, on="MVT_ID")
    pred = D.final.to_numpy(); mv = (D.apt != "LIRF").to_numpy() & (pred <= 3000)
    sysp = pred.copy(); sysp[mv] = np.maximum(pred[mv] + 0.5 * D["corr"].to_numpy()[mv], 0); D["sys"] = sysp
    d = D[D.mo.isin(pair)].merge(pd.read_parquet(OUT / f"cand_{key}.parquet"), on="MVT_ID", how="left")
    yy = d.y.to_numpy(float); b = d.sys.to_numpy(); cand = d.candidate.to_numpy(); p = d.p.to_numpy(); n = d.n.to_numpy()
    elig = np.isfinite(cand) & (p <= .05) & (n <= 3000) & (b <= 3000) & ~d.override.to_numpy(bool); o = yy <= 7200
    for w in [0.1, 0.15, 0.2, 0.3]:
        new = b.copy(); new[elig] = np.maximum(b[elig] + w * (1 - p[elig]) * np.clip(cand[elig] - n[elig], -900, 900), 0)
        e0, e1 = (b - yy) ** 2, (new - yy) ** 2
        mo = {mm: round(np.sqrt(e1[d.mo == mm].mean()) - np.sqrt(e0[d.mo == mm].mean()), 3) for mm in pair}
        print(f"pair {key} w {w:.2f}: patched {elig.sum():,} | RMSE {np.sqrt(e0.mean()):.3f} -> {np.sqrt(e1.mean()):.3f} "
              f"| ordinary MSE gain {100 * (1 - e1[o].sum() / e0[o].sum()):.3f}% | by month {mo}")

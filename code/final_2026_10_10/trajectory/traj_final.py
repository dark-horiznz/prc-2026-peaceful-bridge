"""Raw-trajectory normal-taxi head, production fit on all twelve 2025 months, scoring a ranking file.

Recipe of research_goal220_2026_10_07/trajectory_learning ("strong" screen; its sequence representation, CNN and data
loader are imported unchanged): every matched departure gets a 10-channel x 96-bin tensor of its own aircraft's adsb.lol
points in the two hours before the take-off record; a small temporal CNN (trained on the ordinary 2025 departures,
MSE on y/600, epoch count chosen on days 26-31) encodes it into 32 features + 1 prediction; a LightGBM normal-taxi model (all 227 base features +
the 33 trajectory features; 1,400 trees, lr 0.03, 63 leaves) is fitted on every usable ordinary 2025 departure.
Validation (2025, month pairs held out, applied to the final pipeline): Jan+Jul 290.95 -> 290.68, Apr+Oct 180.61 -> 179.86.

usage: python traj_final.py <out_dir> <rank ADS-B features.parquet> <movements.parquet> <rank 227-feature dump.parquet> <points_dir> [stage]
stages: seq | cnn | lgb | all (default)   ->  <out_dir>/traj_rank.parquet (MVT_ID, candidate)
PRC_TRAJ_TRAIN=<dir>: 2025 training inputs from build_train_inputs.py (default: the research arrays, identical).
PRC_TRAJ_MODELS=<dir>: score with the CNN (cnn_full.pt) and LightGBM (traj_lgbm.txt) already fitted there instead of fitting.
PRC_TRAJ_MAXROWS=<n>: CNN training rows (research protocol 400,000; final file 1,300,000 = all usable ordinary 2025 rows:
  held-out pairs at w 0.3, Jan+Jul -0.27 -> -0.35, Feb+Jun -0.96 -> -1.04, Apr+Oct -1.06 -> -1.19, every month better).
PRC_TRAJ_SEED=<k>: extra seed k of the CNN and the LightGBM (files get the suffix _s<k>); apply_trajectory.py averages the
candidates of the seeds given to it (two seeds vs one, February + June 2025 held out: -0.956 / -0.961 -> -0.980 RMSE).
"""
import json, os, sys, time, gc
from pathlib import Path
import numpy as np, pandas as pd

TL = Path(__file__).resolve().parents[2] / "research_goal220_2026_10_07" / "trajectory_learning"
sys.path.insert(0, str(TL))
import build_sequences as BS   # noqa: E402  (representation, load_day, ACODE)
import cnn_screen as CS         # noqa: E402  (load, sample, make_model)
if os.environ.get("PRC_TRAJ_TRAIN"):   # 2025 training inputs rebuilt by build_train_inputs.py instead of the research arrays
    TL = CS.HERE = Path(os.environ["PRC_TRAJ_TRAIN"]); CS.VAL = TL / "labels.parquet"; CS.INDEX = TL / "departure_index.parquet"

out, feat_path, mov_path, xr_path, points = sys.argv[1:6]
stage = sys.argv[6] if len(sys.argv) > 6 else "all"
OUT = Path(out); OUT.mkdir(parents=True, exist_ok=True)
BS.POINTS = Path(points)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
FITTED = Path(os.environ["PRC_TRAJ_MODELS"]) if os.environ.get("PRC_TRAJ_MODELS") else None
SEED_OFF = int(os.environ.get("PRC_TRAJ_SEED", "0")); SFX = f"_s{SEED_OFF}" if SEED_OFF else ""
MAXROWS = int(os.environ.get("PRC_TRAJ_MAXROWS", "0"))   # CNN training-row cap (final file: 1,300,000 = every usable row)
N_TREES = 1400


def hexkey(h):
    s = str(h)
    return int(s.lstrip("~"), 16) + ((1 << 24) if s.startswith("~") else 0)


# ------------------------------------------------------------------ ranking sequences
if stage in ("seq", "all"):
    f = pd.read_parquet(feat_path, columns=["MVT_ID", "hex", "day", "split", "mvt_ts", "t_takeoff", "partial", "match_cs", "n_pts"])
    f = f[(f.split == "rank") & f.hex.notna()].copy()
    M = pd.read_parquet(mov_path, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC"])
    M = M[M.PHASE == "DEP"].set_index("MVT_ID").reindex(f.MVT_ID)
    f["apt"] = M.ADEP.astype(str).to_numpy(); f["month"] = M.MVT_TIME_UTC.dt.month.to_numpy()
    t = (M.MVT_TIME_UTC - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()
    assert np.nanmax(np.abs(f.mvt_ts.to_numpy() - t)) < 1e-3, "take-off times of the ADS-B match and the movement table differ"
    f["key"] = (np.array([hexkey(h) for h in f.hex], dtype="uint64") << 4) + f.apt.map(BS.ACODE).to_numpy(dtype="uint64")
    f = f.sort_values(["day", "MVT_ID"]).reset_index(drop=True); f["seq_row"] = np.arange(len(f), dtype="int32")
    f.to_parquet(OUT / "matches_rank.parquet", index=False)
    seq = np.lib.format.open_memmap(OUT / "sequences_rank.npy", mode="w+", dtype="float16", shape=(len(f), 10, 96))
    counts = np.zeros((len(f), 2), dtype="int16")
    previous, previous_day = None, None
    for day, d in f.groupby("day", sort=True):
        dt = pd.Timestamp(day); prevday = str((dt - pd.Timedelta("1D")).date()); mv0 = dt.timestamp()
        if previous is None or previous_day != prevday:
            previous = BS.load_day(prevday)
        current = BS.load_day(day); tail = previous[previous["ts"] >= mv0 - 7200]
        pts = np.concatenate([tail, current]); pts = pts[np.lexsort((pts["ts"], pts["key"]))]
        keys = d.key.to_numpy().astype("uint32")
        starts = np.searchsorted(pts["key"], keys, side="left"); ends = np.searchsorted(pts["key"], keys, side="right")
        for row, a, z in zip(d.itertuples(index=False), starts, ends):
            track = pts[a:z]; u, v = np.searchsorted(track["ts"], [row.mvt_ts - 7200, row.mvt_ts], side="left")
            rep, n, nb = BS.representation(track[u:v], row.mvt_ts, row.apt)
            seq[row.seq_row] = rep.astype("float16"); counts[row.seq_row] = [min(n, 32767), nb]
        previous, previous_day = current, day
    seq.flush(); np.save(OUT / "point_counts_rank.npy", counts)
    usable = (counts[:, 0] >= 12) & (counts[:, 1] >= 4)
    log(f"ranking sequences: {len(f):,} matched departures, usable {usable.sum():,}")

# ------------------------------------------------------------------ CNN: full fit on 2025, encode training + ranking rows
if stage in ("cnn", "all"):
    import torch
    torch.set_num_threads(4); device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    protocol, m, v, loc, y, good, usable, h = CS.load(); cfg = dict(protocol["cnn"]); cfg["seed"] += SEED_OFF
    if MAXROWS:
        cfg["maximum_train_rows"] = MAXROWS
    seq_tr = np.load(TL / "sequences_train.npy", mmap_mode="r")
    order = sorted(m.apt.unique()); apt_tr = pd.Categorical(m.apt, categories=order).codes.astype("int64")
    dom = pd.to_datetime(m.day).dt.day.to_numpy()

    def fit(rows, epochs, val=None):
        torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"])
        model = CS.make_model().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]); hist = []
        for e in range(1, epochs + 1):
            model.train(); perm = rng.permutation(rows); sse = 0.0
            for s in range(0, len(perm), cfg["batch_size"]):
                r = perm[s:s + cfg["batch_size"]]
                x = torch.from_numpy(np.asarray(seq_tr[r], dtype="float32")).to(device); a = torch.from_numpy(apt_tr[r]).to(device)
                target = torch.from_numpy((y[r] / 600).astype("float32")).to(device)
                opt.zero_grad(set_to_none=True); p, _ = model(x, a); loss = ((p - target) ** 2).mean(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3); opt.step(); sse += float(loss.detach().cpu()) * len(r)
            msg = f"CNN epoch {e}: train RMSE {np.sqrt(sse / len(rows)) * 600:.1f}"
            if val is not None:
                model.eval(); vs = 0.0
                with torch.no_grad():
                    for s in range(0, len(val), 2048):
                        r = val[s:s + 2048]
                        p, _ = model(torch.from_numpy(np.asarray(seq_tr[r], dtype="float32")).to(device), torch.from_numpy(apt_tr[r]).to(device))
                        vs += float(np.sum((y[r] - np.clip(p.cpu().numpy() * 600, 0, 7200)) ** 2))
                hist.append(vs / len(val)); msg += f"  inner (days 26-31) RMSE {np.sqrt(hist[-1]):.1f}"
            log(msg)
        return model, hist

    if FITTED:
        ck = torch.load(FITTED / f"cnn_full{SFX}.pt"); assert ck["airport_order"] == order
        model = CS.make_model(); model.load_state_dict(ck["state"]); log(f"CNN loaded from {FITTED} ({ck['epochs']} epochs)")
    else:
        # epoch count selected on days 26-31 of every 2025 month (the research recipe's inner split), then refit on all months
        _, hist = fit(CS.sample(good & (dom < 26), h, cfg["maximum_train_rows"]), cfg["max_epochs"], CS.sample(good & (dom >= 26), h, 60000))
        epochs = int(np.argmin(hist)) + 1; log(f"CNN inner-selected epochs: {epochs}")
        model, _ = fit(CS.sample(good, h, cfg["maximum_train_rows"]), epochs)
        torch.save({"state": model.cpu().state_dict(), "epochs": epochs, "airport_order": order}, OUT / f"cnn_full{SFX}.pt")
    model = model.to(device).eval()
    def encode(seq, aptc, idx, dst):
        emb = np.full((len(aptc), 33), np.nan, dtype="float32")
        with torch.no_grad():
            for s in range(0, len(idx), 2048):
                r = idx[s:s + 2048]
                p, z = model(torch.from_numpy(np.asarray(seq[r], dtype="float32")).to(device), torch.from_numpy(aptc[r]).to(device))
                emb[r, :32] = z.cpu().numpy(); emb[r, 32] = np.clip(p.cpu().numpy() * 600, 0, 7200)
        np.save(dst, emb)
    if not FITTED:
        encode(seq_tr, apt_tr, np.flatnonzero(usable), OUT / f"embedding_train{SFX}.npy")
    mr = pd.read_parquet(OUT / "matches_rank.parquet"); cr = np.load(OUT / "point_counts_rank.npy")
    seq_rk = np.load(OUT / "sequences_rank.npy", mmap_mode="r")
    apt_rk = pd.Categorical(mr.apt, categories=order).codes.astype("int64"); assert (apt_rk >= 0).all()
    encode(seq_rk, apt_rk, np.flatnonzero((cr[:, 0] >= 12) & (cr[:, 1] >= 4)), OUT / f"embedding_rank{SFX}.npy")
    log("CNN encoded training and ranking rows")

# ------------------------------------------------------------------ LightGBM normal head: full fit, score ranking rows
if stage == "all":   # PyTorch's and LightGBM's OpenMP runtimes clash in one process on macOS: run this stage in a fresh one
    import subprocess
    subprocess.run([sys.executable, __file__, *sys.argv[1:6], "lgb"], check=True)
if stage == "lgb":
    import lightgbm as lgb
    meta = json.loads((TL / "context_meta.json").read_text()); cols = meta["columns"]; catidx = [cols.index(c) for c in meta["categorical"]]
    if FITTED:
        mdl = lgb.Booster(model_file=str(FITTED / f"traj_lgbm{SFX}.txt")); log(f"LightGBM loaded from {FITTED}")
    else:
        protocol, m, v, loc, y, good, usable, h = CS.load()
        P = json.loads((TL / "strong_protocol.json").read_text())["params"].copy()
        P.update(n_estimators=N_TREES, n_jobs=8, verbosity=-1, force_col_wise=True); P["random_state"] += SEED_OFF
        base = np.load(TL / "context_train.npy", mmap_mode="r"); emb = np.load(OUT / f"embedding_train{SFX}.npy", mmap_mode="r")
        tr = np.flatnonzero(good)
        X = np.empty((len(tr), len(cols) + 33), dtype="float32")
        for s in range(0, len(tr), 50000):
            r = tr[s:s + 50000]; X[s:s + len(r), :len(cols)] = base[r]; X[s:s + len(r), len(cols):] = emb[r]
        log(f"LightGBM fit on {len(tr):,} ordinary 2025 departures, {X.shape[1]} features")
        mdl = lgb.LGBMRegressor(**P).fit(X, y[tr], categorical_feature=catidx).booster_; del X; gc.collect()
        mdl.save_model(str(OUT / f"traj_lgbm{SFX}.txt"))
    # ranking rows: 227 base features in the context column order, categories coded by the saved level lists
    mr = pd.read_parquet(OUT / "matches_rank.parquet"); cr = np.load(OUT / "point_counts_rank.npy")
    use = (cr[:, 0] >= 12) & (cr[:, 1] >= 4)
    R = pd.read_parquet(xr_path).set_index("MVT_ID").reindex(mr.MVT_ID[use])
    Z = np.empty((use.sum(), len(cols) + 33), dtype="float32")
    for j, c in enumerate(meta["numeric"]):
        Z[:, j] = R[c].to_numpy(dtype="float32")
    for j, c in enumerate(meta["categorical"]):
        lv = {s: i + 1 for i, s in enumerate(meta["category_levels"][c])}
        Z[:, len(meta["numeric"]) + j] = R[c].astype(str).map(lv).fillna(0).to_numpy(dtype="float32")
    Z[:, len(cols):] = np.load(OUT / f"embedding_rank{SFX}.npy")[use]
    assert np.isfinite(Z[:, len(cols):]).all()
    cand = mdl.predict(Z)
    pd.DataFrame({"MVT_ID": mr.MVT_ID.to_numpy()[use], "candidate": cand}).to_parquet(OUT / f"traj_rank{SFX}.parquet", index=False)
    log(f"wrote traj_rank{SFX}.parquet: {use.sum():,} ranking departures; candidate mean {cand.mean():.1f}")

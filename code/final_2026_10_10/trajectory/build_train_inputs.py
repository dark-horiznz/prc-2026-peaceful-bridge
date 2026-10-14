"""Training inputs of the raw-trajectory head (2025), rebuilt from durable files; equal to the research arrays it was
validated with (research_goal220_2026_10_07/trajectory_learning: build_sequences.py --split train, prepare_context.py).
usage: python build_train_inputs.py <out_dir> <ADS-B matches.parquet> <movements.parquet> <canonical_X_v24.parquet> <points_dir> [<check_dir>]
  ADS-B matches: adsb/build_features.py output covering 2025 (hex / take-off match per departure, split == "train")
  canonical_X_v24: the 227 base features of the 2025 departures (v24 notebook), category levels taken from it
  check_dir: optional folder with the research arrays to compare against
Writes matches_train.parquet, sequences_train.npy, point_counts_train.npy, context_train.npy, context_meta.json,
labels.parquet (MVT_ID, y), departure_index.parquet (MVT_ID, s), protocol.json, strong_protocol.json.
Use with traj_final.py through PRC_TRAJ_TRAIN=<out_dir>."""
import json, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd

TL = Path(__file__).resolve().parents[2] / "research_goal220_2026_10_07" / "trajectory_learning"
sys.path.insert(0, str(TL))
import build_sequences as BS  # noqa: E402  (representation, load_day, ACODE)

out, feat_path, mov_path, x_path, points = sys.argv[1:6]; check = Path(sys.argv[6]) if len(sys.argv) > 6 else None
OUT = Path(out); OUT.mkdir(parents=True, exist_ok=True); BS.POINTS = Path(points)
log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
sec = lambda s: (s - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()
for f in ["protocol.json", "strong_protocol.json"]:
    shutil.copy(TL / f, OUT / f)

M = pd.read_parquet(mov_path, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "TAXITIME_SEC", "split"])
M = M[(M.PHASE == "DEP") & (M.split == "train")].set_index("MVT_ID")
pd.DataFrame({"MVT_ID": M.index, "y": M.TAXITIME_SEC.to_numpy()}).to_parquet(OUT / "labels.parquet", index=False)
pd.DataFrame({"MVT_ID": M.index, "s": sec(M.SCHED_TIME_UTC)}).to_parquet(OUT / "departure_index.parquet", index=False)

f = pd.read_parquet(feat_path, columns=["MVT_ID", "hex", "day", "split", "mvt_ts", "t_takeoff", "partial", "match_cs", "n_pts"])
f = f[(f.split == "train") & f.hex.notna()].copy(); f["MVT_ID"] = f.MVT_ID.astype("int64"); g = M.reindex(f.MVT_ID)
f["apt"] = g.ADEP.astype(str).to_numpy(); f["month"] = g.MVT_TIME_UTC.dt.month.to_numpy().astype("int8")
assert np.max(np.abs(f.mvt_ts.to_numpy() - sec(g.MVT_TIME_UTC))) < 1e-5
f["key"] = (np.array([int(h, 16) for h in f.hex], dtype="uint32") << 4) + f.apt.map(BS.ACODE).to_numpy(dtype="uint32")
f = f.sort_values(["day", "MVT_ID"]).reset_index(drop=True); f["seq_row"] = np.arange(len(f), dtype="int32")
f.to_parquet(OUT / "matches_train.parquet", index=False); log(f"matches: {len(f):,}")

seq = np.lib.format.open_memmap(OUT / "sequences_train.npy", mode="w+", dtype="float16", shape=(len(f), 10, 96))
counts = np.zeros((len(f), 2), dtype="int16"); previous, previous_day = None, None
for day, d in f.groupby("day", sort=True):
    dt = pd.Timestamp(day); prevday = str((dt - pd.Timedelta("1D")).date()); mv0 = dt.timestamp()
    if previous is None or previous_day != prevday:
        previous = BS.load_day(prevday)
    current = BS.load_day(day); tail = previous[previous["ts"] >= mv0 - 7200]
    pts = np.concatenate([tail, current]); pts = pts[np.lexsort((pts["ts"], pts["key"]))]
    starts = np.searchsorted(pts["key"], d.key.to_numpy(), side="left"); ends = np.searchsorted(pts["key"], d.key.to_numpy(), side="right")
    for row, a, z in zip(d.itertuples(index=False), starts, ends):
        track = pts[a:z]; u, v = np.searchsorted(track["ts"], [row.mvt_ts - 7200, row.mvt_ts], side="left")
        rep, n, nb = BS.representation(track[u:v], row.mvt_ts, row.apt)
        seq[row.seq_row] = rep.astype("float16"); counts[row.seq_row] = [min(n, 32767), nb]
    previous, previous_day = current, day
seq.flush(); np.save(OUT / "point_counts_train.npy", counts); log("sequences built")

meta = json.loads((TL / "context_meta.json").read_text()); nums, cats = meta["numeric"], meta["categorical"]
X = pd.read_parquet(x_path, columns=["MVT_ID"] + nums + cats).set_index("MVT_ID").reindex(f.MVT_ID); assert X.notna().any(axis=1).all()
ctx = np.lib.format.open_memmap(OUT / "context_train.npy", mode="w+", dtype="float32", shape=(len(f), len(nums) + len(cats)))
for j, c in enumerate(nums):
    ctx[:, j] = X[c].to_numpy(dtype="float32")
levels = {}
for j, c in enumerate(cats):
    full = pd.read_parquet(x_path, columns=[c])[c].astype("category"); levels[c] = full.cat.categories.astype(str).tolist()
    lv = {s: i + 1 for i, s in enumerate(levels[c])}; ctx[:, len(nums) + j] = X[c].astype(str).map(lv).fillna(0).to_numpy(dtype="float32")
ctx.flush(); meta.update(category_levels=levels, source=str(x_path), shape=[len(f), len(nums) + len(cats)])
(OUT / "context_meta.json").write_text(json.dumps(meta, indent=2)); log("context built")

if check:
    m0 = pd.read_parquet(check / "matches_train.parquet")
    print("matches identical:", m0[["MVT_ID", "key", "seq_row"]].equals(f[["MVT_ID", "key", "seq_row"]]))
    print("point counts identical:", np.array_equal(np.load(check / "point_counts_train.npy"), counts))
    s0 = np.load(check / "sequences_train.npy", mmap_mode="r"); same = all(np.array_equal(s0[i:i + 100000], seq[i:i + 100000], equal_nan=True) for i in range(0, len(f), 100000))
    print("sequences identical:", same)
    c0 = np.load(check / "context_train.npy", mmap_mode="r"); print("context identical:", all(np.array_equal(c0[i:i + 100000], ctx[i:i + 100000], equal_nan=True) for i in range(0, len(f), 100000)))
    print("category levels identical:", json.loads((check / "context_meta.json").read_text())["category_levels"] == levels)

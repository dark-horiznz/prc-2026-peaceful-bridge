"""Builds PRC_2026_Kumo_Tabular_Kaggle.ipynb (Kaggle GPU notebook).
Reuses the LOAD and FEATURES cells of the v10 Colab notebook so features are identical.
Run:  ../.venv/bin/python build_colab_v10.py && ../.venv/bin/python build_kaggle_kumo.py
Smoke test (CPU, tiny):  PRC_SMOKE=1 PRC_DATA_DIR=... PRC_V10_DIR=... python smoke_kumo.py
"""
import json, pathlib

HERE = pathlib.Path(__file__).resolve().parent
COLAB = HERE.parent / "PRC_2026_Taxi_Out_v10_Colab.ipynb"
NB_PATH = HERE.parent / "PRC_2026_Kumo_Tabular_Kaggle.ipynb"
SMOKE_PATH = HERE / "smoke_kumo.py"

colab = json.loads(COLAB.read_text())
def colab_cell(marker):
    for c in colab["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and marker in s:
            return s
    raise KeyError(marker)
LOAD_CELL = colab_cell("# ===================== LOAD")
FEAT_CELL = colab_cell("# ===================== FEATURES")

cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md(r"""
# PRC 2026 taxi-out · NVIDIA Kumo Tabular add-on (Kaggle GPU)

Kumo Tabular is a pretrained model that predicts from **example rows** given at prediction time — no training.
Here it becomes an extra **normal-taxi model** that is blended with the v10 GBDT normal model.
In a CPU test with the smallest Kumo model and only 5–20k example rows, a blend beat LightGBM-on-2M-rows by 0.5–2.5% on ordinary rows.

**Before running**
1. *Settings → Accelerator → GPU T4 ×2* (P100 also works but is slower in float16).
2. *Settings → Internet → On* (installs the library from GitHub and downloads model weights from Hugging Face).
3. *Add data*: a private Kaggle dataset with **`prc-2026-datasets.zip`** (Kaggle unzips it; either form works).
4. Also attach the private dataset with the **v10 outputs** (`validation_oof.parquet`, `rank_components.parquet`; this account has it as `sorcererbi/prc-v10-fast-outputs`). With it, this notebook picks the blend weight on Jan+Jul 2025 and writes **`peaceful-bridge_v11.parquet`**. Without it, it only writes Kumo's own predictions.

**What it does, per airport** (10 airports, separately — taxi times are airport-specific)
* example rows = up to `CTX` 2025 departures of that airport whose off-block was *not* copied from the schedule, label capped at 7,200 s, sampled with more weight on months near the target month;
* query rows = Jan 2025 and Jul 2025 (validation, with those months excluded from the examples), then Jan 2026 and Jul 2026 (test);
* prediction = mean of Kumo's 999 quantiles (the mean is what RMSE needs).

**Outputs** (in `/kaggle/working`, downloadable from the notebook's Output tab): `kumo_holdout.parquet`, `kumo_rank.parquet`, `kumo_report.json`, and if v10 outputs were attached, `peaceful-bridge_v11.parquet` + `rank_components_v11.parquet`.
Expected time on a T4: roughly 2 h with the large model, `CTX=30000`, 3 estimators (a built-in time budget skips the remaining airports if it runs slower; those rows keep the v10 prediction). Airports run biggest-error-first (Rome, Istanbul, Heathrow, Paris, Barcelona …). The notebook never submits anything.
""")

code(r"""
# ===================== CONFIG =====================
import os
TEAM = "peaceful-bridge"
VERSION = 11                      # output: peaceful-bridge_v11.parquet (only if v10 outputs are attached)
KUMO_SIZE = "large"               # "small" | "medium" | "large"
CTX = 30000                       # example rows per airport per target month (auto-halves on GPU out-of-memory)
N_EST = 3                         # Kumo estimators (ensembled inside the model); more is a bit better and slower
TIME_BUDGET_MIN = 240             # stop starting new airports when the projected time would exceed this (their rows keep the v10 prediction)
AIRPORT_ORDER = ["LIRF", "LTFM", "EGLL", "LFPG", "LEBL", "EDDF", "EHAM", "LEMD", "EDDM", "LSZH"]   # biggest ordinary-row error first
QUERY_BATCH = 8192                # query rows per predict call
SEASON_TAU = 2.0                  # month weight = exp(-circular month distance / tau) when sampling example rows
NORMAL_CAP = 7200
RARE_MIN_COUNT = 30                # categorical levels seen < 30 times -> "RARE" (same as v10)
HOLDOUT_MONTHS = (1, 7)
RUN_VALIDATION = True             # predict Jan+Jul 2025 holdout rows (needed to choose the blend weight)
RUN_TEST = True                   # predict all 344,841 test rows
MIN_GAIN = float(os.environ.get("PRC_MIN_GAIN", "0.005"))                 # write v11 only if ordinary-row RMSE improves by at least 0.5%
# rules (must match v10)
RESID_GATE = (0, 3600); ROME_GS_THRESHOLD = 14000; TIMELINE_PROXY_MIN = 3000; TIMELINE_WEIGHT = 0.75
SMOKE = bool(int(os.environ.get("PRC_SMOKE", "0")))   # tiny CPU test; leave False on Kaggle
if SMOKE:
    KUMO_SIZE, CTX, N_EST, QUERY_BATCH = "small", 1500, 1, 512
""")

code(r"""
# ===================== SETUP =====================
import sys, subprocess, importlib, shutil, time, json, gc, glob, zipfile, warnings, platform
from pathlib import Path
warnings.filterwarnings("ignore")
T_START = time.time()
def log(*a):
    print(f"[{(time.time()-T_START)/60:6.1f} min]", *a, flush=True)
def elapsed_min():
    return (time.time() - T_START) / 60

try:
    import sdm
except ImportError:
    # PyPI only has an empty placeholder; the real package is on GitHub
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/NVIDIA/structured-data-models.git"], check=True)
    importlib.invalidate_caches()
    import sdm
import numpy as np, pandas as pd, torch
IN_KAGGLE = os.path.exists("/kaggle/input")
DEVICE = "cuda" if torch.cuda.is_available() and not SMOKE else "cpu"
log(f"python {platform.python_version()} | torch {torch.__version__} | pandas {pd.__version__} | device {DEVICE}")
if DEVICE == "cuda":
    log("GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
elif not SMOKE:
    print("WARNING: no GPU. Settings > Accelerator > GPU T4 x2")
# optional Hugging Face token from Kaggle secrets (only needed if the weights ever become gated)
if IN_KAGGLE and not os.environ.get("HF_TOKEN"):
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        log("HF_TOKEN loaded from Kaggle secrets")
    except Exception:
        pass
""")

code(r"""
# ===================== DATA =====================
INPUT = Path("/kaggle/input") if IN_KAGGLE else Path(os.environ.get("PRC_DATA_DIR", ".")).resolve()
WORK = Path("/kaggle/working") if IN_KAGGLE else Path(os.environ.get("PRC_WORK_DIR", "./kumo_work")).resolve()
WORK.mkdir(parents=True, exist_ok=True)
DATA = WORK / "data"

def find(pattern, root):
    return sorted(Path(root).rglob(pattern))

if not find("ranking.parquet", INPUT):
    zips = [z for z in find("*.zip", INPUT) if "prc" in z.name.lower()]
    if not zips:
        raise FileNotFoundError("Attach a dataset with prc-2026-datasets.zip (or its extracted parquet files)")
    DATA.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(DATA)
    SRC = DATA
else:
    SRC = INPUT
TRAIN_FILES = [p for p in find("training_202*.parquet", SRC)]
RANK_FILE = find("ranking.parquet", SRC)[0]
TEMPLATE_FILE = find("submitting.parquet", SRC)[0]
assert len(TRAIN_FILES) == 12, f"expected 12 training files, found {len(TRAIN_FILES)}"
V10_DIR = None
v10_hits = find("rank_components.parquet", INPUT if IN_KAGGLE else Path(os.environ.get("PRC_V10_DIR", "/nonexistent")))
if v10_hits and (v10_hits[0].parent / "validation_oof.parquet").exists():
    V10_DIR = v10_hits[0].parent
log("training files:", len(TRAIN_FILES), "| v10 outputs:", V10_DIR)
""")

code(LOAD_CELL)

code(FEAT_CELL)

code(r"""
# ===================== KUMO: per-airport in-context prediction =====================
DROP = set(META) | {"c_apt", "T_minus_stgap", "c_stand_rwy", "c_apt_op", "c_route", "hour_utc", "doy"}   # redundant within one airport
KFEATS = [c for c in FEATS if c not in DROP]
KCATS = [c for c in KFEATS if c in CATS]
log(f"Kumo uses {len(KFEATS)} columns ({len(KCATS)} categorical)")
_model = None
def get_model():
    global _model
    if _model is None:
        _model = sdm.models.KumoTabular(task="regression", size=KUMO_SIZE, device=DEVICE)
    return _model

def month_weights(months, target_month):
    d = np.abs(months - target_month); d = np.minimum(d, 12 - d)
    return np.exp(-d / SEASON_TAU)

def pick_context(pool, target_month, n, seed):
    if len(pool) <= n:
        return pool
    w = month_weights(pool.mo.to_numpy(), target_month); w = w / w.sum()
    idx = np.random.default_rng(seed).choice(len(pool), size=n, replace=False, p=w)
    return pool.iloc[np.sort(idx)]

def kumo_predict(ctx, qry, seed, amp=True):
    # returns (mean, q05, q50, q95) arrays for qry rows
    df = pd.concat([ctx[KFEATS], qry[KFEATS]], ignore_index=True)
    df["target"] = np.r_[np.clip(ctx.y.to_numpy(), 0, NORMAL_CAP), np.full(len(qry), np.nan)]
    for c in KCATS:
        df[c] = df[c].astype(str).astype("category")
    st = sdm.infer_stypes(df, overrides={"target": "numerical"})
    tab = sdm.TableTensor.from_pandas(df=df, stypes=st, device=DEVICE)
    nc = len(ctx); m = get_model()
    gen = torch.Generator(device=DEVICE).manual_seed(seed)   # must live on the same device as the data
    out = []
    with torch.inference_mode(), torch.amp.autocast(DEVICE, dtype=torch.float16, enabled=(DEVICE == "cuda" and amp)):
        m.fit(x=tab[:nc].drop_columns("target"), y=tab[:nc, "target"], num_estimators=N_EST, generator=gen)
        for s in range(nc, nc + len(qry), QUERY_BATCH):
            e = min(s + QUERY_BATCH, nc + len(qry))
            q = m.predict(tab[s:e].drop_columns("target")).numerical.float().cpu().numpy()
            out.append(q)
        m.clear()
    q = np.vstack(out)
    del tab; gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()
    if not np.isfinite(q).all():
        raise FloatingPointError("non-finite Kumo output")
    return q.mean(1), q[:, 49], q[:, 499], q[:, 949]

def run_block(pool, qry, target_month, seed, label):
    # pool: candidate example rows; qry: rows to predict. Halves the context on GPU out-of-memory.
    n = CTX
    while True:
        try:
            t0 = time.time()
            ctx = pick_context(pool, target_month, n, seed)
            try:
                res = kumo_predict(ctx, qry, seed, amp=True)
            except FloatingPointError:
                log(f"{label}: half precision gave non-finite values, retrying in full precision")
                res = kumo_predict(ctx, qry, seed, amp=False)
            log(f"{label}: context {len(ctx):,}  queries {len(qry):,}  ({time.time()-t0:.0f}s)")
            return res
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            if n <= 2000:
                raise RuntimeError(f"{label}: out of GPU memory even with {n:,} example rows")
            n //= 2
            log(f"{label}: out of GPU memory, retrying with context {n:,}")

ORD = (X.is_fill == 0) & (X.y <= NORMAL_CAP) & (X.split == "train")
phases = (["holdout"] if RUN_VALIDATION else []) + (["rank"] if RUN_TEST else [])
parts = {ph: [] for ph in phases}
airports = [a for a in AIRPORT_ORDER if a in set(X.apt.unique())] + sorted(set(X.apt.unique()) - set(AIRPORT_ORDER))
apt_minutes = []
HARD_FAILS = 0
HOLDOUT_FOLD = X.mo.isin(HOLDOUT_MONTHS)     # same fold as the v10 models: both months are excluded from the example rows
for apt in airports:
    need = (np.mean(apt_minutes) * 1.15) if apt_minutes else 0.0
    if apt_minutes and elapsed_min() + need > TIME_BUDGET_MIN:
        log(f"time budget: {elapsed_min():.0f} min elapsed + ~{need:.0f} min needed for {apt} > {TIME_BUDGET_MIN}; skipping the remaining airports (they keep the v10 prediction)")
        break
    t_apt = time.time()
    for phase in phases:
        for tm in HOLDOUT_MONTHS:
            if phase == "holdout":
                pool = X[ORD & (X.apt == apt) & ~HOLDOUT_FOLD]
                qry = X[(X.split == "train") & (X.apt == apt) & (X.mo == tm)]
            else:
                pool = X[ORD & (X.apt == apt)]
                qry = X[(X.split == "rank") & (X.apt == apt) & (X.mo == tm)]
            if SMOKE:
                qry = qry.iloc[:300]
            if len(qry) == 0:
                continue
            label = f"{phase} {apt} m{tm:02d}"
            o = qry[["MVT_ID"]].copy()
            try:
                mean, q05, q50, q95 = run_block(pool, qry, tm, seed=1000 * tm + len(apt), label=label)
                o["n_kumo"] = mean; o["kumo_q05"] = q05; o["kumo_q50"] = q50; o["kumo_q95"] = q95
                HARD_FAILS = 0
            except Exception as ex:
                HARD_FAILS += 1
                print(f"!! {label} failed ({type(ex).__name__}: {ex}); these rows fall back to the v10 model")
                o["n_kumo"] = np.nan; o["kumo_q05"] = np.nan; o["kumo_q50"] = np.nan; o["kumo_q95"] = np.nan
                if HARD_FAILS >= 3:
                    raise RuntimeError(f"3 blocks in a row failed (last: {type(ex).__name__}: {ex}); stopping instead of producing an empty result") from ex
            parts[phase].append(o)
        pd.concat(parts[phase], ignore_index=True).to_parquet(WORK / f"kumo_{phase}.parquet", index=False)   # checkpoint after every phase
    apt_minutes.append((time.time() - t_apt) / 60)
    log(f"airport {apt} done in {apt_minutes[-1]:.1f} min")
results = {}
for phase in phases:
    res = pd.concat(parts[phase], ignore_index=True)
    res.to_parquet(WORK / f"kumo_{phase}.parquet", index=False)
    results[phase] = res
    log(f"{phase}: {res.n_kumo.notna().sum():,} rows predicted -> kumo_{phase}.parquet")
""")

code(r"""
# ===================== BLEND WITH v10 (if its outputs are attached) =====================
def assemble(frame, p, n):
    gs = frame.g_SCHED.to_numpy("float64"); ga = frame.g_AOBT.to_numpy("float64")
    fin = frame.aobt_missing.to_numpy() == 0
    ev = p * gs + (1 - p) * n
    pred = ev.copy(); rule = np.full(len(ev), "ev", dtype=object)
    rome = (frame.apt.to_numpy() == "LIRF") & ~fin & (gs > ROME_GS_THRESHOLD)
    pred[rome] = gs[rome]; rule[rome] = "rome_gap"
    tl = (frame.arv3_minus_T.to_numpy() < 0) & (np.nan_to_num(ga, nan=-1) > TIMELINE_PROXY_MIN)
    pred[tl] = TIMELINE_WEIGHT * ga[tl] + (1 - TIMELINE_WEIGHT) * ev[tl]; rule[tl] = "landed_before_takeoff"
    return np.clip(pred, 0, None), rule

def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))
REPORT = {"kumo_size": KUMO_SIZE, "ctx": CTX, "n_est": N_EST, "smoke": SMOKE}

if "holdout" in results:
    # Kumo alone on ordinary holdout rows (needs labels only, works without v10)
    h = results["holdout"].merge(X[["MVT_ID", "y", "apt", "is_fill"]], on="MVT_ID")
    ok = (h.is_fill == 0) & (h.y <= NORMAL_CAP) & h.n_kumo.notna()
    REPORT["kumo_alone_ordinary_rmse"] = rmse(h.y[ok], h.n_kumo[ok])
    REPORT["kumo_alone_by_airport"] = h[ok].assign(e=(h.y - h.n_kumo) ** 2).groupby("apt").e.mean().pow(.5).round(1).to_dict()
    log("Kumo alone, ordinary holdout rows:", round(REPORT["kumo_alone_ordinary_rmse"], 2))

W_BEST = None
if V10_DIR is not None and "holdout" in results:
    oof = pd.read_parquet(V10_DIR / "validation_oof.parquet").merge(results["holdout"][["MVT_ID", "n_kumo"]], on="MVT_ID", how="left")
    clean = (oof.is_fill == 0) & (oof.y <= NORMAL_CAP)
    nk = oof.n_kumo.fillna(oof.n).to_numpy()
    base = rmse(oof.y[clean], oof.n[clean])
    grid = {}
    for w in np.round(np.arange(0, 1.0001, 0.05), 2):
        grid[float(w)] = rmse(oof.y[clean], ((1 - w) * oof.n + w * nk)[clean])
    W_BEST = min(grid, key=grid.get)
    per_apt = {}
    for a, g in oof[clean].groupby("apt"):
        nkg = g.n_kumo.fillna(g.n)
        per_apt[a] = {"v10": rmse(g.y, g.n), "kumo": rmse(g.y, nkg), "blend": rmse(g.y, (1 - W_BEST) * g.n + W_BEST * nkg)}
    n_new = (1 - W_BEST) * oof.n.to_numpy() + W_BEST * nk
    pred_new, _ = assemble(oof, oof.p.to_numpy(), n_new)
    e_old = (oof.y - oof.pred) ** 2; e_new = (oof.y - pred_new) ** 2
    REPORT["blend"] = {"v10_ordinary_rmse": base, "best_weight": W_BEST, "best_ordinary_rmse": grid[W_BEST],
                       "gain_pct": 100 * (1 - grid[W_BEST] / base), "grid": grid, "per_airport": per_apt,
                       "system_all_rows_v10": float(np.sqrt(e_old.mean())), "system_all_rows_blend": float(np.sqrt(e_new.mean())),
                       "system_ex_top10_v10": float(np.sqrt(np.sort(e_old)[::-1][10:].sum() / len(e_old))),
                       "system_ex_top10_blend": float(np.sqrt(np.sort(e_new)[::-1][10:].sum() / len(e_new)))}
    b = REPORT["blend"]
    print("\n========== BLEND ON JAN+JUL 2025 HOLDOUT ==========")
    print(f"ordinary rows: v10 {base:.2f} -> blend {grid[W_BEST]:.2f} at Kumo weight {W_BEST}  ({b['gain_pct']:.2f}% better)")
    print(f"all rows:      v10 {b['system_all_rows_v10']:.2f} -> {b['system_all_rows_blend']:.2f}   | excluding worst 10: {b['system_ex_top10_v10']:.2f} -> {b['system_ex_top10_blend']:.2f}")
    print(pd.DataFrame(per_apt).T.round(1).to_string())

if V10_DIR is not None and "rank" in results and W_BEST is not None:
    comp = pd.read_parquet(V10_DIR / "rank_components.parquet").merge(results["rank"][["MVT_ID", "n_kumo"]], on="MVT_ID", how="left")
    use = REPORT["blend"]["gain_pct"] >= 100 * MIN_GAIN and W_BEST > 0
    w = W_BEST if use else 0.0
    comp["n_v10"] = comp.n
    comp["n"] = (1 - w) * comp.n_v10 + w * comp.n_kumo.fillna(comp.n_v10)
    comp["pred"], comp["rule"] = assemble(comp, comp.p.to_numpy(), comp.n.to_numpy())
    comp.to_parquet(WORK / "rank_components_v11.parquet", index=False)
    if use:
        template = pd.read_parquet(TEMPLATE_FILE); ID, TGT = "MVT_ID_mvt", "TAXITIME_SEC_mvt"
        assert template.columns.tolist() == [ID, TGT]
        pm = pd.Series(comp.pred.to_numpy(), index=comp.MVT_ID.to_numpy()); assert pm.index.is_unique
        sub = template[[ID]].copy(); sub[TGT] = sub[ID].astype("int64").map(pm)
        assert len(sub) == 344841 and sub[TGT].notna().all() and (sub[TGT] >= 0).all()
        sub[TGT] = np.rint(sub[TGT]).clip(0, np.iinfo(np.int32).max).astype("int32")
        name = f"{TEAM}_v{VERSION}.parquet"; sub.to_parquet(WORK / name, index=False)
        back = pd.read_parquet(WORK / name); assert back[ID].equals(template[ID])
        log(f"wrote {name}: Kumo weight {w}, rules {comp.rule.value_counts().to_dict()}")
        REPORT["submission"] = name
    else:
        log(f"Kumo blend gain {REPORT['blend']['gain_pct']:.2f}% is below {100*MIN_GAIN:.1f}%: no v11 submission written")
elif V10_DIR is None:
    log("v10 outputs not attached: saved Kumo predictions only (kumo_holdout.parquet, kumo_rank.parquet)")

REPORT["minutes"] = round((time.time() - T_START) / 60, 1)
json.dump(REPORT, open(WORK / "kumo_report.json", "w"), indent=1, default=float)
log("done; files in", WORK, ":", sorted(p.name for p in WORK.glob("*.parquet")) + ["kumo_report.json"])
""")


def to_nb(cells):
    out = []
    for kind, src in cells:
        lines = [l + "\n" for l in src.split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            c["execution_count"] = None; c["outputs"] = []
        out.append(c)
    return {"cells": out,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
            "nbformat": 4, "nbformat_minor": 4}


NB_PATH.write_text(json.dumps(to_nb(cells), indent=1))
SMOKE_PATH.write_text("\n\n".join(src for kind, src in cells if kind == "code"))
print("wrote", NB_PATH, "and", SMOKE_PATH)

"""Builds PRC_2026_Taxi_Out_v10_Colab.ipynb (Colab GPU notebook) from the cells below.
Run:  ../.venv/bin/python build_colab_v10.py
Smoke test locally (CPU, tiny):  PRC_SMOKE=1 PRC_ZIP=~/Downloads/prc-2026-datasets.zip python smoke_v10.py
"""
import json, pathlib

HERE = pathlib.Path(__file__).resolve().parent
NB_PATH = HERE.parent / "PRC_2026_Taxi_Out_v10_Colab.ipynb"
SMOKE_PATH = HERE / "smoke_v10.py"

cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

md(r"""
# PRC 2026 taxi-out · v10 (Colab or Kaggle GPU)

**What this notebook does**

1. Takes the official `prc-2026-datasets.zip`: on Colab upload it when asked; on Kaggle attach it as a dataset (zip or extracted). On Kaggle, CatBoost uses both T4 GPUs.
2. Builds ~95 features per departure (timestamps, traffic counts, stand re-use, arrivals' taxi-in, schedule anchors).
3. Trains the structure that scored **290.11** (v9 file, 1 Oct), with a stronger normal-taxi model:
   * **copy detector** `p` = P(recorded off-block = scheduled time) — CatBoost + XGBoost (+ LightGBM if ≥ 8 CPU cores), log-loss
   * **normal-taxi model** `n` — same engines, squared error, rows not copied, label capped at 7,200 s;
     blended with a *correction-to-Eurocontrol* model used only when the Eurocontrol estimate is 0–3,600 s
   * **expected value** `p·g + (1−p)·n`, with `g` = takeoff − scheduled time
   * **overrides**: Rome rows without Eurocontrol off-block and `g > 14,000 s` → `g`; rows where Eurocontrol shows the flight landed before the recorded takeoff and the estimate is > 3,000 s → `0.75·estimate + 0.25·EV`
4. **Validation** (Jan + Jul 2025 held out, same months as the test): scores every part, picks engine blend weights on ordinary rows, and prints a comparison with V7 (329.44) and the 1-Oct LightGBM version (322.51, public 290.11).
5. Retrains on all of 2025 with several seeds, predicts the 344,841 test departures, checks the file against the template and downloads:
   * `peaceful-bridge_v10.parquet` (submission) · `prc_v10_outputs.zip` (components, validation report, OOF, config) · optional `prc_v10_models.zip`

**Runtime**: GPU runtime (T4 is fine). Roughly 1.5–2.5 h on a T4 with validation and 3 seeds; set `FINAL_SEEDS = (0,)` or `RUN_VALIDATION = False` to go faster.
No API keys or Drive needed. The notebook never uploads anything to the competition.
""")

code(r"""
# ===================== CONFIG =====================
import os
TEAM = "peaceful-bridge"
VERSION = 10                       # -> peaceful-bridge_v10.parquet (v9 was the 1-Oct submission)
RUN_VALIDATION = True              # Jan+Jul 2025 holdout; picks blend weights + iteration counts
HOLDOUT_MONTHS = (1, 7)
FINAL_SEEDS = (0, 1, 2)            # seeds averaged in the final fit (each seed = one full set of models)
ENGINES = "auto"                   # "auto" = catboost + xgboost (+ lightgbm when >= 8 CPU cores), or e.g. ["catboost"]
RARE_MIN_COUNT = 30                # categorical levels seen < 30 times -> "RARE"
NORMAL_CAP = 7200                  # label cap for the normal-taxi model
RESID_CLIP = 3000                  # clip for the correction-to-Eurocontrol target
RESID_GATE = (0, 3600)             # correction model only used when Eurocontrol estimate is in this range
ROME_GS_THRESHOLD = 14000          # Rome, no Eurocontrol off-block, schedule gap above this -> predict the gap
TIMELINE_PROXY_MIN = 3000          # "landed before recorded takeoff" rule needs estimate above this
TIMELINE_WEIGHT = 0.75             # share of the Eurocontrol estimate in that rule (ITY340-type rows)
DOWNLOAD_MODELS = False            # also download the (large) model files
SAVE_TO_DRIVE = False              # also copy outputs to Google Drive (asks for permission)
SMOKE = bool(int(os.environ.get("PRC_SMOKE", "0")))   # tiny end-to-end test; leave False in Colab
""")

code(r"""
# ===================== SETUP =====================
import sys, subprocess, importlib, shutil, time, json, gc, glob, zipfile, warnings, platform
from pathlib import Path
warnings.filterwarnings("ignore")
T_START = time.time()
def log(*a):
    print(f"[{(time.time()-T_START)/60:6.1f} min]", *a, flush=True)

def ensure(mod, pkg):
    try:
        return importlib.import_module(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
        return importlib.import_module(mod)

cb = ensure("catboost", "catboost")
xgb = ensure("xgboost", "xgboost>=2.0")
lgb = ensure("lightgbm", "lightgbm")
import numpy as np, pandas as pd

def has_gpu():
    if shutil.which("nvidia-smi") is None:
        return False
    return subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0

GPU = has_gpu() and not SMOKE
N_CPU = os.cpu_count() or 2
if ENGINES == "auto":
    ENGINES = ["catboost", "xgboost"] + (["lightgbm"] if (N_CPU >= 8 or SMOKE) else [])
IN_COLAB = "google.colab" in sys.modules
KAGGLE_INPUT = Path(os.environ.get("PRC_KAGGLE_INPUT", "/kaggle/input"))
IN_KAGGLE = KAGGLE_INPUT.exists()
N_GPU = 0
if GPU:
    N_GPU = len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.startswith("GPU")])
log(f"python {platform.python_version()} | pandas {pd.__version__} | catboost {cb.__version__} | xgboost {xgb.__version__} | lightgbm {lgb.__version__}")
log(f"GPU={GPU} ({N_GPU} devices)  CPUs={N_CPU}  engines={ENGINES}  colab={IN_COLAB}  kaggle={IN_KAGGLE}  smoke={SMOKE}")
if GPU:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
elif not SMOKE:
    print("WARNING: no GPU found. Runtime > Change runtime type > GPU. CPU will be very slow.")
""")

code(r"""
# ===================== DATA: upload / locate / extract =====================
if IN_COLAB:
    BASE = Path("/content")
elif IN_KAGGLE:
    BASE = Path(os.environ.get("PRC_BASE", "/kaggle/working"))
else:
    BASE = Path(os.environ.get("PRC_BASE", ".")).resolve()
WORK = BASE / "prc2026"; OUT = WORK / "outputs"; MODELS = WORK / "models"
# on Kaggle, unzip to temporary space so the raw data is not saved as notebook output
DATA = Path(os.environ.get("PRC_TMP", "/tmp")) / "prc2026_data" if IN_KAGGLE else WORK / "data"
for p in (DATA, OUT, MODELS):
    p.mkdir(parents=True, exist_ok=True)

def find_zip():
    env = os.environ.get("PRC_ZIP")
    if env and Path(env).expanduser().exists():
        return Path(env).expanduser()
    roots = [KAGGLE_INPUT] if IN_KAGGLE else []
    roots.append(BASE)
    for root in roots:
        for pat in ("prc-2026-datasets*.zip", "*prc*2026*.zip", "*.zip"):
            hits = sorted(root.rglob(pat)) if root == KAGGLE_INPUT else sorted(root.glob(pat))
            if hits:
                return hits[0]
    return None

SRC = DATA
if IN_KAGGLE and sorted(KAGGLE_INPUT.rglob("ranking.parquet")):
    SRC = KAGGLE_INPUT            # Kaggle already unzipped the dataset
    log("using extracted files under", SRC)
else:
    zpath = find_zip()
    if zpath is None and IN_COLAB:
        from google.colab import files
        print("Upload prc-2026-datasets.zip")
        up = files.upload()
        zpath = BASE / next(iter(up))
    if zpath is None:
        raise FileNotFoundError("prc-2026-datasets.zip not found (Kaggle: attach the dataset; Colab: upload it)")
    log("zip:", zpath, f"{zpath.stat().st_size/1e6:.0f} MB")
    if not (DATA / "ranking.parquet").exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(DATA)
def one(pattern):
    hits = sorted(SRC.rglob(pattern))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits
TRAIN_FILES = one("training_202*.parquet")
RANK_FILE = one("ranking.parquet")[0]
TEMPLATE_FILE = one("submitting.parquet")[0]
assert len(TRAIN_FILES) == 12, f"expected 12 monthly training files, found {len(TRAIN_FILES)}"
log("files ok:", len(TRAIN_FILES), "training months +", RANK_FILE.name, "+", TEMPLATE_FILE.name)
""")

code(r"""
# ===================== LOAD =====================
def load_all():
    tr = pd.concat([pd.read_parquet(f) for f in TRAIN_FILES], ignore_index=True); tr["split"] = "train"
    rk = pd.read_parquet(RANK_FILE); rk["split"] = "rank"
    df = pd.concat([tr, rk], ignore_index=True); del tr, rk
    df.columns = [c.replace("_mvt", "") if c.endswith("_mvt") else c.replace("_flt", "_f") for c in df.columns]
    df["MVT_ID"] = df["MVT_ID"].astype("int64")
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            s = df[c]
            if getattr(s.dt, "tz", None) is not None:
                s = s.dt.tz_convert("UTC").dt.tz_localize(None)
            df[c] = s.astype("datetime64[us]")          # pin the unit: all time maths below assume microseconds
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype) in ("string", "str"):
            df[c] = df[c].astype("category")
    return df

df = load_all()
log("loaded", df.shape, f"{df.memory_usage(deep=True).sum()/1e9:.2f} GB")
print(df.groupby(["split", "PHASE"], observed=True).size())
""")

code(r"""
# ===================== FEATURES =====================
TZ = {"EDDF": "Europe/Berlin", "EDDM": "Europe/Berlin", "EGLL": "Europe/London", "EHAM": "Europe/Amsterdam",
      "LEBL": "Europe/Madrid", "LEMD": "Europe/Madrid", "LFPG": "Europe/Paris", "LIRF": "Europe/Rome",
      "LSZH": "Europe/Zurich", "LTFM": "Europe/Istanbul"}
NS = 10**6   # microseconds per second
I64MIN = np.iinfo("int64").min

def sx(s):
    return s.astype("string").fillna("NA").astype(str)

def i64(s):
    # datetime64[us] -> int64 microseconds; NaT -> int64 min
    return s.to_numpy(dtype="datetime64[us]").view("int64")

def cnt_window(ev, q, lo, hi):
    return (np.searchsorted(ev, q + hi * NS, "left") - np.searchsorted(ev, q + lo * NS, "left")).astype("float32")

def build_features(df):
    t0 = time.time()
    df = df.copy()
    df["apt"] = np.where(df.PHASE == "DEP", sx(df.ADEP), sx(df.ADES))
    df["period"] = df.MVT_TIME_UTC.dt.year * 100 + df.MVT_TIME_UTC.dt.month
    dep = df[df.PHASE == "DEP"].copy().reset_index(drop=True)
    arr = df[df.PHASE == "ARR"].copy().reset_index(drop=True)
    n = len(dep); T = dep.MVT_TIME_UTC
    X = pd.DataFrame(index=dep.index)
    X["MVT_ID"] = dep.MVT_ID.values
    X["split"] = dep.split.astype(str).values
    X["period"] = dep.period.values
    X["y"] = dep.TAXITIME_SEC.astype("float64").values
    X["apt"] = dep.apt.values
    for c in ["SCHED_TIME_UTC", "LOBT_f", "IOBT_f", "EOBT_1_f", "AOBT_3_f", "ARVT_1_f", "ARVT_3_f"]:
        X["g_" + c.split("_")[0]] = (T - dep[c]).dt.total_seconds().astype("float32")
    X["a_minus_s"] = (dep.AOBT_3_f - dep.SCHED_TIME_UTC).dt.total_seconds().astype("float32")
    X["a_minus_l"] = (dep.AOBT_3_f - dep.LOBT_f).dt.total_seconds().astype("float32")
    X["a_minus_e"] = (dep.AOBT_3_f - dep.EOBT_1_f).dt.total_seconds().astype("float32")
    X["l_minus_s"] = (dep.LOBT_f - dep.SCHED_TIME_UTC).dt.total_seconds().astype("float32")
    X["e_minus_i"] = (dep.EOBT_1_f - dep.IOBT_f).dt.total_seconds().astype("float32")
    X["arv3_minus_arv1"] = (dep.ARVT_3_f - dep.ARVT_1_f).dt.total_seconds().astype("float32")
    X["flt_dur3"] = (dep.ARVT_3_f - dep.AOBT_3_f).dt.total_seconds().astype("float32")
    X["flt_dur1"] = (dep.ARVT_1_f - dep.EOBT_1_f).dt.total_seconds().astype("float32")
    X["arv3_minus_T"] = (dep.ARVT_3_f - T).dt.total_seconds().astype("float32")
    X["aobt_sec_nonzero"] = (dep.AOBT_3_f.dt.second != 0).astype("float32").where(dep.AOBT_3_f.notna())
    X["aobt_missing"] = dep.AOBT_3_f.isna().astype("int8")
    X["T_sec"] = T.dt.second.astype("float32")
    X["hour_utc"] = T.dt.hour.astype("float32")
    X["mod_utc"] = (T.dt.hour * 60 + T.dt.minute).astype("float32")
    X["dow"] = T.dt.dayofweek.astype("float32")
    X["doy"] = T.dt.dayofyear.astype("float32")
    X["month"] = T.dt.month.astype("float32")
    lh = np.full(n, np.nan, "float32")
    for a, tz in TZ.items():
        idx = np.flatnonzero(dep.apt.values == a)
        if len(idx):
            lt = T.iloc[idx].dt.tz_localize("UTC").dt.tz_convert(tz)
            lh[idx] = lt.dt.hour.values + lt.dt.minute.values / 60
    X["local_hour"] = lh
    X["c_apt"] = dep.apt.values
    X["c_rwy"] = (dep.apt + "|" + sx(dep.RUNWAY)).values
    X["c_stand"] = (dep.apt + "|" + sx(dep.STAND)).values
    X["c_stand_pref"] = (dep.apt + "|" + sx(dep.STAND).str.extract(r"^([A-Z]*\d?)", expand=False).fillna("NA")).values
    X["c_stand_rwy"] = (X.c_stand + "|" + sx(dep.RUNWAY)).values
    X["c_actype"] = sx(dep.AIRCRAFT_TYPE).values
    X["c_wtc"] = sx(dep.WK_TBL_CAT_f).values
    X["c_op"] = sx(dep.AIRCRAFT_OPERATOR_f).str[:12].values
    X["c_apt_op"] = (dep.apt + "|" + X.c_op).values
    X["c_mkt"] = sx(dep.MARKET_SEGMENT_f).values
    X["c_ftype"] = sx(dep.FLIGHT_TYPE_f).values
    X["c_ades"] = sx(dep.ADES).values
    X["c_route"] = (dep.apt + "|" + sx(dep.ADES)).values
    X["c_fpref"] = sx(dep.FLIGHT).str.extract(r"^([A-Z]+)", expand=False).fillna("NA").values
    X["c_flight"] = (dep.apt + "|" + sx(dep.FLIGHT)).values
    X["c_rule"] = sx(dep.FLIGHT_RULE).values
    X["fn_num"] = pd.to_numeric(sx(dep.FLIGHT).str.extract(r"(\d+)", expand=False), errors="coerce").astype("float32").values
    X["cs_eq_flight"] = (sx(dep.CALLSIGN_f) == sx(dep.FLIGHT)).astype("float32").values
    X["ades_changed"] = (sx(dep.ADES_f) != sx(dep.ADES_FILED_f)).astype("float32").values
    X["actype_mismatch"] = (sx(dep.AIRCRAFT_TYPE) != sx(dep.AIRCRAFT_TYPE_f)).astype("float32").values
    X["flight_id_missing"] = dep.FLIGHT_ID.isna().astype("float32").values

    newcols = {}
    def put(name, idx, vals):
        if name not in newcols:
            newcols[name] = np.full(n, np.nan, "float32")
        newcols[name][idx] = vals
    Tn = i64(dep.MVT_TIME_UTC); An = i64(dep.AOBT_3_f); Aok = dep.AOBT_3_f.notna().to_numpy()
    Sn = i64(dep.SCHED_TIME_UTC)
    rwy_d = sx(dep.RUNWAY).to_numpy(); st_d = sx(dep.STAND).to_numpy()
    arr_T = i64(arr.MVT_TIME_UTC); arr_B = i64(arr.BLOCK_TIME_UTC); arr_Bok = arr.BLOCK_TIME_UTC.notna().to_numpy()
    arr_st = sx(arr.STAND).to_numpy(); arr_rwy = sx(arr.RUNWAY).to_numpy()
    arr_tin = arr.TAXITIME_SEC.astype("float64").to_numpy()
    arr_fill = ((arr.BLOCK_TIME_UTC - arr.SCHED_TIME_UTC).dt.total_seconds().abs() <= 6).to_numpy()
    arr_apt = arr.apt.to_numpy(); arr_per = arr.period.to_numpy()
    for (a, per), idx in dep.groupby(["apt", "period"]).indices.items():
        aidx = np.flatnonzero((arr_apt == a) & (arr_per == per))
        q = Tn[idx]; dT = np.sort(q)
        for lo, hi, nm in [(-300, 0, "dep_p5"), (-900, 0, "dep_p15"), (-1800, 0, "dep_p30"), (-3600, 0, "dep_p60"), (0, 900, "dep_n15"), (0, 1800, "dep_n30")]:
            put(nm, idx, cnt_window(dT, q, lo, hi))
        aT = np.sort(arr_T[aidx])
        for lo, hi, nm in [(-900, 0, "arr_p15"), (-1800, 0, "arr_p30"), (-3600, 0, "arr_p60"), (0, 900, "arr_n15"), (0, 1800, "arr_n30")]:
            put(nm, idx, cnt_window(aT, q, lo, hi))
        pa = np.sort(An[idx][Aok[idx]])
        for lo, hi, nm in [(-1800, 0, "push_p30_T"), (-900, 0, "push_p15_T"), (0, 900, "push_n15_T")]:
            put(nm, idx, cnt_window(pa, q, lo, hi))
        ok = Aok[idx]
        if ok.any():
            qa = An[idx][ok]
            put("push_p15_A", idx[ok], cnt_window(pa, qa, -900, 0))
            put("dep_during_proxy", idx[ok], np.searchsorted(dT, q[ok], "left") - np.searchsorted(dT, qa, "left"))
            put("arr_during_proxy", idx[ok], np.searchsorted(aT, q[ok], "left") - np.searchsorted(aT, qa, "left"))
            ends = np.sort(Tn[idx][ok])
            put("occ_at_T", idx, np.searchsorted(pa, q, "right") - np.searchsorted(ends, q, "right"))
            put("occ_at_A", idx[ok], np.searchsorted(pa, qa, "right") - np.searchsorted(ends, qa, "right"))
        put("dep_since_sched", idx, np.searchsorted(dT, q, "left") - np.searchsorted(dT, Sn[idx], "left"))
        okB = arr_Bok[aidx]
        aL = arr_T[aidx][okB]; aB = arr_B[aidx][okB]; tin = arr_tin[aidx][okB]; afill = arr_fill[aidx][okB]
        o = np.argsort(aL); aL, aB, tin, afill = aL[o], aB[o], tin[o], afill[o]
        cs = np.r_[0, np.cumsum(np.clip(tin, 0, 3600))]; cf = np.r_[0, np.cumsum(afill)]
        for lo, hi, nm in [(-1800, 0, "tin_p30"), (-3600, 0, "tin_p60"), (-900, 900, "tin_c15"), (-7200, -1800, "tin_p120_30")]:
            i0 = np.searchsorted(aL, q + lo * NS, "left"); i1 = np.searchsorted(aL, q + hi * NS, "left")
            c = (i1 - i0).astype("float32")
            put(nm + "_mean", idx, np.where(c > 0, (cs[i1] - cs[i0]) / np.maximum(c, 1), np.nan))
            if nm == "tin_p60":
                put("arrfill_p60", idx, np.where(c > 0, (cf[i1] - cf[i0]) / np.maximum(c, 1), np.nan))
        sB = np.sort(aB)
        put("arr_taxiing_at_T", idx, np.searchsorted(aL, q, "right") - np.searchsorted(sB, q, "right"))
        rw_all = rwy_d[idx]
        for rw in np.unique(rw_all):
            ridx = idx[rw_all == rw]; rq = Tn[ridx]; rT = np.sort(rq)
            put("rdep_p10", ridx, cnt_window(rT, rq, -600, 0))
            put("rdep_p30", ridx, cnt_window(rT, rq, -1800, 0))
            put("rdep_n10", ridx, cnt_window(rT, rq, 0, 600))
            pos = np.searchsorted(rT, rq, "left")
            put("rgap_prev", ridx, np.where(pos > 0, (rq - rT[np.maximum(pos - 1, 0)]) / NS, np.nan))
            nxt = np.searchsorted(rT, rq, "right")
            put("rgap_next", ridx, np.where(nxt < len(rT), (rT[np.minimum(nxt, len(rT) - 1)] - rq) / NS, np.nan))
            rarr = np.sort(arr_T[aidx][arr_rwy[aidx] == rw])
            put("rarr_p10", ridx, cnt_window(rarr, rq, -600, 0))
            rok = Aok[ridx]
            if rok.any():
                put("rdep_during_proxy", ridx[rok], np.searchsorted(rT, rq[rok], "left") - np.searchsorted(rT, An[ridx][rok], "left"))
            put("rdep_since_sched", ridx, np.searchsorted(rT, rq, "left") - np.searchsorted(rT, Sn[ridx], "left"))
        st_all = st_d[idx]; ast = arr_st[aidx][okB]
        o2 = np.argsort(aB); aB2 = aB[o2]; ast2 = ast[o2]
        SENT = np.iinfo("int64").max // 2
        for s in np.unique(st_all):
            sidx = idx[st_all == s]; sq = Tn[sidx]
            ev = aB2[ast2 == s]
            if len(ev) == 0:
                ev = np.array([SENT], dtype="int64")
            pos = np.searchsorted(ev, sq, "left")
            put("st_arr_gap1", sidx, np.where(pos >= 1, (sq - ev[np.maximum(pos - 1, 0)]) / NS, np.nan))
            put("st_arr_gap2", sidx, np.where(pos >= 2, (sq - ev[np.maximum(pos - 2, 0)]) / NS, np.nan))
            nv = ev[np.minimum(pos, len(ev) - 1)]
            put("st_arr_next", sidx, np.where((pos < len(ev)) & (nv < SENT // 2), (nv - sq) / NS, np.nan))
            sT = np.sort(sq); p2 = np.searchsorted(sT, sq, "left")
            put("st_dep_prev_gap", sidx, np.where(p2 >= 1, (sq - sT[np.maximum(p2 - 1, 0)]) / NS, np.nan))
            prevT = np.where(p2 >= 1, sT[np.maximum(p2 - 1, 0)], sq - 86400 * NS)
            put("st_arr_since_prevdep", sidx, np.searchsorted(ev, sq, "left") - np.searchsorted(ev, prevT, "left"))
            sok = Aok[sidx]
            if sok.any():
                put("st_arr_after_A", sidx[sok], np.searchsorted(ev, sq[sok], "left") - np.searchsorted(ev, An[sidx][sok], "left"))
            put("st_arr_after_S", sidx, np.searchsorted(ev, sq, "left") - np.searchsorted(ev, Sn[sidx], "left"))
    for k, v in newcols.items():
        X[k] = v
    X["b30"] = dep.MVT_TIME_UTC.dt.floor("30min").values
    g = X.groupby(["apt", "b30"])["g_AOBT"]
    c = g.transform("count"); sm = g.transform("sum")
    X["apt30_proxy_mean_ex"] = np.where(c > 1, (sm - X.g_AOBT.fillna(0)) / (c - X.g_AOBT.notna()), np.nan).astype("float32")
    X["apt30_proxy_med"] = g.transform("median").astype("float32")
    X["rwy30_proxy_med"] = X.groupby(["c_rwy", "b30"])["g_AOBT"].transform("median").astype("float32")
    X["apt30_gs_med"] = X.groupby(["apt", "b30"])["g_SCHED"].transform("median").astype("float32")
    X = X.drop(columns=["b30"])
    X["T_minus_stgap"] = X.st_arr_gap1
    X["proxy_minus_stgap1"] = X.g_AOBT - X.st_arr_gap1
    X["gs_minus_stgap1"] = X.g_SCHED - X.st_arr_gap1
    log(f"features built {X.shape} in {time.time()-t0:.0f}s")
    return X

X = build_features(df)
del df; gc.collect()

CATS = [c for c in X.columns if c.startswith("c_")]
for c in CATS:
    vc = X[c].value_counts()
    rare = vc.index[vc < RARE_MIN_COUNT]
    if len(rare):
        X.loc[X[c].isin(rare), c] = "RARE"
    X[c] = X[c].astype("category")
X["mo"] = (X.period % 100).astype(int)
X["is_fill"] = ((X.y - X.g_SCHED).abs() <= 10).astype("int8")
META = ["MVT_ID", "split", "period", "y", "apt", "mo", "is_fill"]
FEATS = [c for c in X.columns if c not in META]
NUMS = [c for c in FEATS if c not in CATS]
X[NUMS] = X[NUMS].astype("float32")
TR = (X.split == "train").to_numpy(); RK = (X.split == "rank").to_numpy()
log(f"{len(FEATS)} features ({len(CATS)} categorical); train {TR.sum():,}  test {RK.sum():,}; copied-schedule share {X.is_fill[TR].mean():.4f}")
assert RK.sum() == 344841, RK.sum()
""")

code(r"""
# ===================== MODEL ENGINES =====================
# Every fit returns (best_iteration, [predictions for each matrix in `preds`], model).
# kind: "reg" (squared error) or "clf" (log-loss probability).
MAXIT = {"catboost": {"reg": 8000, "clf": 4000}, "xgboost": {"reg": 8000, "clf": 4000}, "lightgbm": {"reg": 6000, "clf": 3000}}
if SMOKE:
    MAXIT = {e: {"reg": 40, "clf": 30} for e in MAXIT}
EARLY = 30 if SMOKE else 200

def fit_catboost(kind, Xtr, ytr, Xva, yva, preds, seed, iters):
    from catboost import CatBoostRegressor, CatBoostClassifier, Pool
    p = dict(depth=8, learning_rate=0.06, l2_leaf_reg=6, iterations=iters, random_seed=seed,
             task_type="GPU" if GPU else "CPU", border_count=254 if GPU else 128, one_hot_max_size=10,
             max_ctr_complexity=2, allow_writing_files=False, verbose=500 if not SMOKE else 0, metric_period=50)
    if not GPU:
        p["thread_count"] = N_CPU
    else:
        p["devices"] = "0:1" if N_GPU >= 2 else "0"
    if kind == "reg":
        m = CatBoostRegressor(loss_function="RMSE", **p)
    else:
        m = CatBoostClassifier(loss_function="Logloss", **p)
    tr_pool = Pool(Xtr, ytr, cat_features=CATS)
    if Xva is not None:
        m.fit(tr_pool, eval_set=Pool(Xva, yva, cat_features=CATS), early_stopping_rounds=EARLY, use_best_model=True)
        best = m.get_best_iteration() + 1
    else:
        m.fit(tr_pool); best = iters
    out = []
    for Z in preds:
        pool = Pool(Z, cat_features=CATS)
        out.append(m.predict(pool) if kind == "reg" else m.predict_proba(pool)[:, 1])
    return best, out, m

def fit_xgboost(kind, Xtr, ytr, Xva, yva, preds, seed, iters):
    p = dict(device="cuda" if GPU else "cpu", tree_method="hist", learning_rate=0.04, max_depth=9 if kind == "reg" else 8,
             min_child_weight=50, subsample=0.8, colsample_bytree=0.7, reg_lambda=10, max_bin=256,
             max_cat_to_onehot=4, max_cat_threshold=64, seed=seed,
             objective="reg:squarederror" if kind == "reg" else "binary:logistic",
             eval_metric="rmse" if kind == "reg" else "logloss")
    if not GPU:
        p["nthread"] = N_CPU
    dtr = xgb.QuantileDMatrix(Xtr, ytr, enable_categorical=True, max_bin=256)
    evals = []
    if Xva is not None:
        evals = [(xgb.DMatrix(Xva, yva, enable_categorical=True), "valid")]
    m = xgb.train(p, dtr, num_boost_round=iters, evals=evals, early_stopping_rounds=EARLY if evals else None,
                  verbose_eval=500 if not SMOKE else False)
    best = (m.best_iteration + 1) if evals else iters
    out = [m.predict(xgb.DMatrix(Z, enable_categorical=True), iteration_range=(0, best)) for Z in preds]
    del dtr; gc.collect()
    return best, out, m

def fit_lightgbm(kind, Xtr, ytr, Xva, yva, preds, seed, iters):
    p = dict(objective="regression" if kind == "reg" else "binary", learning_rate=0.05,
             num_leaves=255 if kind == "reg" else 127, min_data_in_leaf=100 if kind == "reg" else 200,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, cat_smooth=50,
             min_data_per_group=100, max_cat_threshold=64, cat_l2=10, verbose=-1, num_threads=N_CPU, seed=seed)
    dtr = lgb.Dataset(Xtr, ytr, categorical_feature=CATS, free_raw_data=False)
    cbs, valid = [], []
    if Xva is not None:
        valid = [lgb.Dataset(Xva, yva, reference=dtr)]
        cbs = [lgb.early_stopping(EARLY, verbose=False)]
    m = lgb.train(p, dtr, num_boost_round=iters, valid_sets=valid, callbacks=cbs)
    best = m.best_iteration if (Xva is not None and m.best_iteration > 0) else iters
    out = [m.predict(Z, num_iteration=best) for Z in preds]
    return best, out, m

FIT = {"catboost": fit_catboost, "xgboost": fit_xgboost, "lightgbm": fit_lightgbm}

def subsample_idx(mask, seed=0):
    idx = np.flatnonzero(mask)
    if SMOKE and len(idx) > 40000:
        idx = np.random.default_rng(seed).choice(idx, 40000, replace=False)
    return idx

def train_targets(Xpart):
    # returns dict of (row_index_array, target) for the three model kinds
    y = Xpart.y.to_numpy(); ga = Xpart.g_AOBT.to_numpy(); fill = Xpart.is_fill.to_numpy() == 1
    fin = Xpart.aobt_missing.to_numpy() == 0
    gate = fin & (ga > RESID_GATE[0]) & (ga <= RESID_GATE[1])
    return {
        "detector": (np.ones(len(y), bool), fill.astype("int8"), "clf"),
        "direct":   (~fill, np.clip(y, 0, NORMAL_CAP), "reg"),
        "resid":    (~fill & gate, np.clip(np.clip(y, 0, NORMAL_CAP) - ga, -RESID_CLIP, RESID_CLIP), "reg"),
    }
log("engines ready:", ENGINES)
""")

code(r"""
# ===================== SYSTEM ASSEMBLY (shared by validation and final) =====================
def assemble(frame, p, n_direct, n_resid, r_weight):
    # frame: rows with g_SCHED, g_AOBT, aobt_missing, apt, arv3_minus_T. Returns dict of arrays.
    gs = frame.g_SCHED.to_numpy("float64"); ga = frame.g_AOBT.to_numpy("float64")
    fin = frame.aobt_missing.to_numpy() == 0
    gate = fin & (ga > RESID_GATE[0]) & (ga <= RESID_GATE[1])
    n = np.where(gate, (1 - r_weight) * n_direct + r_weight * (ga + n_resid), n_direct)
    ev = p * gs + (1 - p) * n
    pred = ev.copy(); rule = np.full(len(ev), "ev", dtype=object)
    rome = (frame.apt.to_numpy() == "LIRF") & ~fin & (gs > ROME_GS_THRESHOLD)
    pred[rome] = gs[rome]; rule[rome] = "rome_gap"
    tl = (frame.arv3_minus_T.to_numpy() < 0) & (np.nan_to_num(ga, nan=-1) > TIMELINE_PROXY_MIN)
    pred[tl] = TIMELINE_WEIGHT * ga[tl] + (1 - TIMELINE_WEIGHT) * ev[tl]; rule[tl] = "landed_before_takeoff"
    return {"n": n, "ev": ev, "pred": np.clip(pred, 0, None), "rule": rule}

def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))

def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def simplex_grid(k, step=0.1):
    if k == 1:
        return [np.array([1.0])]
    pts = []
    m = int(round(1 / step))
    def rec(prefix, left, depth):
        if depth == k - 1:
            pts.append(np.array(prefix + [left]) * step); return
        for i in range(left + 1):
            rec(prefix + [i], left - i, depth + 1)
    rec([], m, 0)
    return pts
""")

code(r"""
# ===================== VALIDATION: Jan + Jul 2025 held out =====================
DEFAULT_ITERS = {e: {"detector": 2500, "direct": 5000, "resid": 5000} for e in ENGINES}
if SMOKE:
    DEFAULT_ITERS = {e: {"detector": 30, "direct": 40, "resid": 40} for e in ENGINES}
BEST_ITERS = {e: {k: [] for k in ("detector", "direct", "resid")} for e in ENGINES}
oof_parts = []
VAL_REPORT = {}
if RUN_VALIDATION:
    Xtr_all = X[TR]
    for h in HOLDOUT_MONTHS:
        trm = (Xtr_all.mo != h).to_numpy(); vam = ~trm
        Xt = Xtr_all[trm]; Xv = Xtr_all[vam]
        tv = train_targets(Xv); tt = train_targets(Xt)
        o = Xv[["MVT_ID", "y", "apt", "mo", "aobt_missing", "g_AOBT", "g_SCHED", "arv3_minus_T", "is_fill"]].copy()
        for e in list(ENGINES):
            try:
                if os.environ.get("PRC_FAIL_ENGINE") == e:
                    raise RuntimeError("simulated engine failure (test)")
                for kind_name, (mask_t, yt, kind) in tt.items():
                    mask_v, yv, _ = tv[kind_name]
                    idx = subsample_idx(mask_t, seed=h)
                    t0 = time.time()
                    best, (pv,), _m = FIT[e](kind, Xt.iloc[idx][FEATS], yt[idx], Xv[mask_v][FEATS], yv[mask_v], [Xv[FEATS]], 0, MAXIT[e][kind])
                    BEST_ITERS[e][kind_name].append(best)
                    o[f"{e}_{kind_name}"] = pv
                    log(f"holdout {h:02d} {e:9s} {kind_name:8s} best_iter {best:5d}  ({time.time()-t0:.0f}s)")
                    del _m; gc.collect()
            except Exception as ex:
                print(f"!! engine {e} failed in validation ({type(ex).__name__}: {ex}); dropping it and continuing")
                ENGINES.remove(e); gc.collect()
        oof_parts.append(o)
    if not ENGINES:
        raise RuntimeError("all engines failed")
    oof = pd.concat(oof_parts, ignore_index=True)

    # ---- 1) detector: engine weights by log-loss
    yf = oof.is_fill.to_numpy()
    best_w, best_ll = None, 9e9
    for w in simplex_grid(len(ENGINES), 0.1):
        p = sum(wi * oof[f"{e}_detector"].to_numpy() for wi, e in zip(w, ENGINES))
        ll = logloss(yf, p)
        if ll < best_ll: best_ll, best_w = ll, w
    W_DET = dict(zip(ENGINES, map(float, best_w)))
    P = sum(W_DET[e] * oof[f"{e}_detector"].to_numpy() for e in ENGINES)
    VAL_REPORT["detector"] = {"weights": W_DET, "logloss": best_ll,
                              "per_engine_logloss": {e: logloss(yf, oof[f"{e}_detector"].to_numpy()) for e in ENGINES}}

    # ---- 2) normal model: per-engine residual weight, then engine weights, on ordinary rows
    clean = (yf == 0) & (oof.y.to_numpy() <= NORMAL_CAP)
    yv = oof.y.to_numpy()
    R_W = {}; n_eng = {}
    for e in ENGINES:
        best = None
        for r in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75):
            n = assemble(oof, P, oof[f"{e}_direct"].to_numpy(), oof[f"{e}_resid"].to_numpy(), r)["n"]
            s = rmse(yv[clean], n[clean])
            if best is None or s < best[0]: best = (s, r, n)
        R_W[e] = best[1]; n_eng[e] = best[2]
    best_w, best_s = None, 9e9
    for w in simplex_grid(len(ENGINES), 0.1):
        n = sum(wi * n_eng[e] for wi, e in zip(w, ENGINES))
        s = rmse(yv[clean], n[clean])
        if s < best_s: best_s, best_w = s, w
    W_NORM = dict(zip(ENGINES, map(float, best_w)))
    VAL_REPORT["normal"] = {"resid_weight": R_W, "engine_weights": W_NORM, "rmse_ordinary_rows": best_s,
                            "per_engine_rmse_ordinary": {e: rmse(yv[clean], n_eng[e][clean]) for e in ENGINES}}

    # ---- 3) full system, uncapped
    def system(oofp, Pp, wn):
        nd = sum(wn[e] * oofp[f"{e}_direct"].to_numpy() for e in ENGINES)
        # blend per engine with its own residual weight, then mix engines
        n_mix = sum(wn[e] * assemble(oofp, Pp, oofp[f"{e}_direct"].to_numpy(), oofp[f"{e}_resid"].to_numpy(), R_W[e])["n"] for e in ENGINES)
        return assemble(oofp, Pp, n_mix, np.zeros(len(oofp)), 0.0)   # n already blended
    res = system(oof, P, W_NORM)
    oof["p"] = P; oof["n"] = res["n"]; oof["ev"] = res["ev"]; oof["pred"] = res["pred"]; oof["rule"] = res["rule"]
    e2 = (yv - res["pred"]) ** 2; fin = oof.aobt_missing.to_numpy() == 0
    srt = np.sort(e2)[::-1]
    summ = {"all": float(np.sqrt(e2.mean())), "rows_with_eurocontrol_offblock": float(np.sqrt(e2[fin].mean())),
            "rows_without": float(np.sqrt(e2[~fin].mean())), "excluding_worst_10_rows": float(np.sqrt(srt[10:].sum() / len(e2)))}
    for h in HOLDOUT_MONTHS:
        summ[f"month_{h:02d}"] = float(np.sqrt(e2[oof.mo.to_numpy() == h].mean()))
    VAL_REPORT["system"] = summ
    VAL_REPORT["per_airport"] = oof.assign(e2=e2).groupby("apt").e2.mean().pow(0.5).round(1).to_dict()
    eq = {e: 1 / len(ENGINES) for e in ENGINES}
    VAL_REPORT["system_equal_engine_weights"] = rmse(yv, system(oof, P, eq)["pred"])
    for e in ENGINES:
        one = {k: float(k == e) for k in ENGINES}
        pe = oof[f"{e}_detector"].to_numpy()
        VAL_REPORT.setdefault("system_single_engine", {})[e] = rmse(yv, system(oof, pe, one)["pred"])
    # calibration of the detector
    bins = pd.cut(P, [0, .02, .05, .1, .2, .3, .5, .7, .9, 1.0], include_lowest=True)
    calib = pd.DataFrame({"bin": bins, "p": P, "y": yf}).groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    calib.to_csv(OUT / "detector_calibration.csv")
    VAL_REPORT["iterations"] = {e: {k: list(map(int, v)) for k, v in d.items()} for e, d in BEST_ITERS.items()}
    oof.to_parquet(OUT / "validation_oof.parquet", index=False)
    json.dump(VAL_REPORT, open(OUT / "validation_report.json", "w"), indent=1, default=float)

    print("\n================ VALIDATION (Jan+Jul 2025 held out, uncapped RMSE) ================")
    print(f"  this run, all rows            : {summ['all']:8.2f}")
    for h in HOLDOUT_MONTHS: print(f"  this run, month {h:02d}           : {summ[f'month_{h:02d}']:8.2f}")
    print(f"  rows with Eurocontrol off-block: {summ['rows_with_eurocontrol_offblock']:8.2f}")
    print(f"  excluding worst 10 rows       : {summ['excluding_worst_10_rows']:8.2f}")
    print(f"  equal engine weights          : {VAL_REPORT['system_equal_engine_weights']:8.2f}")
    for e, v in VAL_REPORT["system_single_engine"].items(): print(f"  {e:9s} alone               : {v:8.2f}")
    print("  reference: V7 329.44 (Jan 348.90, Jul 312.87) | 1-Oct LightGBM v9-file 322.51 (Jan 346.37, Jul 301.91, ex-top10 256.37) -> public 290.11")
    print("  detector weights", W_DET, " log-loss", round(best_ll, 4))
    print("  normal weights  ", W_NORM, " residual weight per engine", R_W, " ordinary-row RMSE", round(best_s, 2))
    print("  per airport", VAL_REPORT["per_airport"])
    print(calib.round(3).to_string())
else:
    W_DET = {e: 1 / len(ENGINES) for e in ENGINES}
    W_NORM = {e: 1 / len(ENGINES) for e in ENGINES}
    R_W = {e: 0.5 for e in ENGINES}

FINAL_ITERS = {}
for e in ENGINES:
    FINAL_ITERS[e] = {}
    for k in ("detector", "direct", "resid"):
        v = BEST_ITERS[e][k]
        FINAL_ITERS[e][k] = int(np.ceil(np.mean(v) * 1.1)) if v else DEFAULT_ITERS[e][k]
log("final iterations:", FINAL_ITERS)
gc.collect()
""")

code(r"""
# ===================== FINAL FIT on all of 2025, predict the test set =====================
Xtr_all = X[TR]; Xrk = X[RK].reset_index(drop=True)
tt = train_targets(Xtr_all)
comp = Xrk[["MVT_ID", "apt", "aobt_missing", "g_AOBT", "g_SCHED", "arv3_minus_T"]].copy()
seeds = FINAL_SEEDS if not SMOKE else (0,)
for e in list(ENGINES):
    try:
        for kind_name, (mask_t, yt, kind) in tt.items():
            acc = np.zeros(len(Xrk))
            for s in seeds:
                idx = subsample_idx(mask_t, seed=100 + s)
                t0 = time.time()
                _, (pr,), m = FIT[e](kind, Xtr_all.iloc[idx][FEATS], yt[idx], None, None, [Xrk[FEATS]], s, FINAL_ITERS[e][kind_name])
                acc += pr / len(seeds)
                stem = MODELS / f"{e}_{kind_name}_seed{s}"
                try:
                    if e == "catboost": m.save_model(str(stem) + ".cbm")
                    elif e == "xgboost": m.save_model(str(stem) + ".json")
                    else: m.save_model(str(stem) + ".txt")
                except Exception as ex:
                    print("model save failed:", ex)
                log(f"final {e:9s} {kind_name:8s} seed {s}  iters {FINAL_ITERS[e][kind_name]}  ({time.time()-t0:.0f}s)")
                del m; gc.collect()
            comp[f"{e}_{kind_name}"] = acc
    except Exception as ex:
        print(f"!! engine {e} failed in final fit ({type(ex).__name__}: {ex}); dropping it")
        ENGINES.remove(e); gc.collect()
if not ENGINES:
    raise RuntimeError("all engines failed")
# renormalise blend weights over the engines that survived
for W in (W_DET, W_NORM):
    for k in list(W):
        if k not in ENGINES: W.pop(k)
    tot = sum(W.values())
    for k in W: W[k] = W[k] / tot if tot > 0 else 1 / len(W)
P_rk = sum(W_DET[e] * comp[f"{e}_detector"].to_numpy() for e in ENGINES)
n_rk = sum(W_NORM[e] * assemble(comp, P_rk, comp[f"{e}_direct"].to_numpy(), comp[f"{e}_resid"].to_numpy(), R_W[e])["n"] for e in ENGINES)
res = assemble(comp, P_rk, n_rk, np.zeros(len(comp)), 0.0)
comp["p"] = P_rk; comp["n"] = res["n"]; comp["ev"] = res["ev"]; comp["pred"] = res["pred"]; comp["rule"] = res["rule"]
comp.to_parquet(OUT / "rank_components.parquet", index=False)
log("test predictions done;", comp.rule.value_counts().to_dict())
print(comp.pred.describe(percentiles=[.001, .01, .5, .99, .999]).round(1))
""")

code(r"""
# ===================== WRITE + CHECK SUBMISSION =====================
template = pd.read_parquet(TEMPLATE_FILE)
ID, TGT = "MVT_ID_mvt", "TAXITIME_SEC_mvt"
assert template.columns.tolist() == [ID, TGT], template.columns.tolist()
pm = pd.Series(comp.pred.to_numpy(), index=comp.MVT_ID.to_numpy())
assert pm.index.is_unique
sub = template[[ID]].copy()
sub[TGT] = sub[ID].astype("int64").map(pm)
assert len(sub) == len(template) == 344841
assert sub[TGT].notna().all() and np.isfinite(sub[TGT]).all() and (sub[TGT] >= 0).all()
sub[TGT] = np.rint(sub[TGT]).clip(0, np.iinfo(np.int32).max).astype("int32")
SUB_NAME = f"{TEAM}_v{VERSION}.parquet"
sub.to_parquet(OUT / SUB_NAME, index=False)
back = pd.read_parquet(OUT / SUB_NAME)
assert back.columns.tolist() == [ID, TGT] and back[ID].equals(template[ID]) and len(back) == 344841
log(f"submission OK: {OUT/SUB_NAME}  rows {len(back):,}  mean {back[TGT].mean():.1f}  max {back[TGT].max():,}")

# optional: compare with an earlier submission if you uploaded one (e.g. peaceful-bridge_v9.parquet)
for prev in sorted(BASE.glob(f"{TEAM}_v*.parquet")):
    if prev.name == SUB_NAME: continue
    old = pd.read_parquet(prev)
    if old[ID].equals(back[ID]):
        d = back[TGT].astype(float) - old[TGT].astype(float)
        print(f"vs {prev.name}: RMS difference {np.sqrt((d**2).mean()):.1f} s, rows changed by >1000 s: {(d.abs()>1000).sum()}")
""")

code(r"""
# ===================== PACKAGE + DOWNLOAD =====================
import platform as _pf
config = {k: v for k, v in dict(TEAM=TEAM, VERSION=VERSION, RUN_VALIDATION=RUN_VALIDATION, HOLDOUT_MONTHS=HOLDOUT_MONTHS,
          FINAL_SEEDS=FINAL_SEEDS, ENGINES=ENGINES, RARE_MIN_COUNT=RARE_MIN_COUNT, NORMAL_CAP=NORMAL_CAP, RESID_CLIP=RESID_CLIP,
          RESID_GATE=RESID_GATE, ROME_GS_THRESHOLD=ROME_GS_THRESHOLD, TIMELINE_PROXY_MIN=TIMELINE_PROXY_MIN,
          TIMELINE_WEIGHT=TIMELINE_WEIGHT, W_DET=W_DET, W_NORM=W_NORM, R_W=R_W, FINAL_ITERS=FINAL_ITERS, GPU=GPU,
          versions=dict(python=_pf.python_version(), pandas=pd.__version__, catboost=cb.__version__, xgboost=xgb.__version__, lightgbm=lgb.__version__),
          minutes=round((time.time() - T_START) / 60, 1), smoke=SMOKE).items()}
json.dump(config, open(OUT / "run_config.json", "w"), indent=1, default=str)
out_zip = WORK / f"prc_v{VERSION}_outputs.zip"
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.glob("*")):
        z.write(f, f.name)
mod_zip = WORK / f"prc_v{VERSION}_models.zip"
with zipfile.ZipFile(mod_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(MODELS.glob("*")):
        z.write(f, f.name)
log(f"outputs zip {out_zip.stat().st_size/1e6:.1f} MB | models zip {mod_zip.stat().st_size/1e6:.1f} MB")
if IN_KAGGLE:
    shutil.rmtree(MODELS, ignore_errors=True)   # the zip holds them; avoids saving every model twice
    shutil.copy(OUT / SUB_NAME, BASE / SUB_NAME)  # submission at the top of the Output tab
    log("Kaggle outputs:", sorted(str(p.relative_to(BASE)) for p in BASE.rglob("*") if p.is_file()))
if SAVE_TO_DRIVE and IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    dst = Path("/content/drive/MyDrive/prc2026_v10"); dst.mkdir(parents=True, exist_ok=True)
    for f in [OUT / SUB_NAME, out_zip] + ([mod_zip] if DOWNLOAD_MODELS else []):
        shutil.copy(f, dst / f.name)
    log("copied to", dst)
if IN_COLAB:
    from google.colab import files
    files.download(str(OUT / SUB_NAME))
    files.download(str(out_zip))
    if DOWNLOAD_MODELS:
        files.download(str(mod_zip))
log("done")
""")

md(r"""
### Reading the results
* **Validation block**: compare `this run, all rows` with the references (V7 329.44; 1-Oct LightGBM 322.51 → public 290.11). Lower is better. Because a handful of rows dominate, also look at `excluding worst 10 rows` (1-Oct: 256.37) — it tracks the ordinary-row quality the new engines are meant to improve.
* `detector_calibration.csv`: predicted vs actual copy rates should agree within a few points in every band.
* `rank_components.parquet`: per test row — `p`, `n`, `ev`, `pred`, `rule`, and each engine's raw outputs.
* Submit `peaceful-bridge_v10.parquet` only if the validation all-rows score is at or below ~322 and the excluding-top-10 score improved.
""")


def to_nb(cells):
    nb_cells = []
    for kind, src in cells:
        lines = [l + "\n" for l in src.split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            c["execution_count"] = None; c["outputs"] = []
        nb_cells.append(c)
    return {"cells": nb_cells,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


NB_PATH.write_text(json.dumps(to_nb(cells), indent=1))
SMOKE_PATH.write_text("\n\n".join(src for kind, src in cells if kind == "code"))
print("wrote", NB_PATH, "and", SMOKE_PATH)

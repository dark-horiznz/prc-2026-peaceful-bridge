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
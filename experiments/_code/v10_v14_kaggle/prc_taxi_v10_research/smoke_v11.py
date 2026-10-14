# ===================== CONFIG =====================
import os
TEAM = "peaceful-bridge"
VERSION = 11                       # -> peaceful-bridge_v11.parquet
HOLDOUT_MONTHS = (1, 7)            # held out together in ONE validation fold
FINAL_SEEDS = (0, 1)                 # more seeds = slower
ENGINES = ["xgboost", "catboost"]  # order matters: fastest first
GUARD_MIN = 270                    # do not start another engine after this many minutes
RARE_MIN_COUNT = 30
NORMAL_CAP = 7200
RESID_CLIP = 3000
RESID_GATE = (0, 3600)
ROME_GS_THRESHOLD = 14000
TIMELINE_PROXY_MIN = 3000
TIMELINE_WEIGHT = 0.75
RUN_VALIDATION = True              # (kept for the shared setup cell; validation always runs here)
DOWNLOAD_MODELS = False
SAVE_TO_DRIVE = False
SMOKE = bool(int(os.environ.get("PRC_SMOKE", "0")))   # tiny CPU test; leave False on Kaggle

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

# ===================== EXTRA FEATURES: public weather (METAR) + rotation matching =====================
"""Weather features from public METAR reports (Iowa Environmental Mesonet archive, ICAO stations).

fetch(dir)            -> downloads one CSV per airport for 2025-01-01 .. 2026-08-02
build_weather(dep)    -> DataFrame of wx_* features aligned to `dep` (needs apt, MVT_TIME_UTC, RUNWAY)

All features use only reports issued at or before the departure's takeoff time (no future information).
"""
import os, re, glob, time, urllib.request
import numpy as np, pandas as pd

AIRPORTS = ["EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"]
FIELDS = ["tmpf", "dwpf", "drct", "sknt", "gust", "vsby", "skyl1", "skyl2", "skyl3", "skyc1", "skyc2", "skyc3", "wxcodes", "alti", "p01i", "metar"]
URL = ("https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={st}&" + "&".join(f"data={f}" for f in FIELDS) +
       "&year1=2025&month1=1&day1=1&year2=2026&month2=8&day2=2&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&direct=no&report_type=3&report_type=4")


def fetch(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for st in AIRPORTS:
        path = os.path.join(out_dir, f"{st}.csv")
        if os.path.exists(path) and os.path.getsize(path) > 100000:
            continue
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(URL.format(st=st), path)
                break
            except Exception as ex:
                time.sleep(5)


def load_reports(out_dir):
    frames = []
    for st in AIRPORTS:
        df = pd.read_csv(os.path.join(out_dir, f"{st}.csv"), na_values=["M"], low_memory=False)
        df["station"] = st
        frames.append(df)
    wx = pd.concat(frames, ignore_index=True)
    wx["valid"] = pd.to_datetime(wx["valid"]).astype("datetime64[us]")
    for c in ["tmpf", "dwpf", "drct", "sknt", "gust", "vsby", "skyl1", "skyl2", "skyl3", "alti", "p01i"]:
        wx[c] = pd.to_numeric(wx[c], errors="coerce")
    code = wx["wxcodes"].fillna("").astype(str)
    wx["wx_ts"] = code.str.contains("TS").astype("float32")
    wx["wx_fz"] = code.str.contains("FZ").astype("float32")
    wx["wx_snow"] = code.str.contains(r"SN|SG|PL|GS").astype("float32")
    wx["wx_rain"] = code.str.contains(r"RA|DZ").astype("float32")
    wx["wx_fog"] = code.str.contains("FG").astype("float32")
    wx["wx_mist"] = code.str.contains(r"BR|HZ").astype("float32")
    wx["wx_shower"] = code.str.contains("SH").astype("float32")
    wx["wx_heavy"] = code.str.contains(r"\+").astype("float32")
    ceil = np.full(len(wx), np.nan)
    for i in (1, 2, 3):
        cov = wx[f"skyc{i}"].astype(str).isin(["BKN", "OVC", "VV"]).to_numpy()
        h = wx[f"skyl{i}"].to_numpy(dtype=float)
        cand = np.where(cov, h, np.nan)
        ceil = np.fmin(ceil, cand) if i > 1 else cand
    wx["ceiling_ft"] = np.where(np.isnan(ceil), 20000.0, ceil)
    wx["temp_c"] = (wx.tmpf - 32) / 1.8
    wx["dew_c"] = (wx.dwpf - 32) / 1.8
    wx["spread_c"] = wx.temp_c - wx.dew_c
    wx["vis_m"] = (wx.vsby * 1609.34).clip(upper=10000)
    wx["wind_kt"] = wx.sknt
    wx["gust_kt"] = wx.gust.fillna(wx.sknt)
    wx["low_vis_proc"] = ((wx.vis_m < 800) | (wx.ceiling_ft < 200)).astype("float32")
    wx["precip_in"] = wx.p01i.fillna(0.0)
    keep = ["station", "valid", "temp_c", "spread_c", "drct", "wind_kt", "gust_kt", "vis_m", "ceiling_ft", "alti", "precip_in",
            "wx_ts", "wx_fz", "wx_snow", "wx_rain", "wx_fog", "wx_mist", "wx_shower", "wx_heavy", "low_vis_proc"]
    wx = wx[keep].sort_values(["station", "valid"]).drop_duplicates(["station", "valid"], keep="last").reset_index(drop=True)
    return wx


def add_rolling(wx):
    """Backward-looking window summaries per station (reports within the previous 3 h / 1 h, including the current one)."""
    out = []
    for st, g in wx.groupby("station", sort=False):
        g = g.set_index("valid").sort_index()
        r3 = g.rolling("3h")
        r1 = g.rolling("1h")
        g["r3_gust_max"] = r3["gust_kt"].max()
        g["r3_vis_min"] = r3["vis_m"].min()
        g["r3_ceiling_min"] = r3["ceiling_ft"].min()
        g["r3_ts"] = r3["wx_ts"].max()
        g["r3_snow"] = r3["wx_snow"].max()
        g["r3_rain_share"] = r3["wx_rain"].mean()
        g["r3_precip"] = r3["precip_in"].sum()
        g["r1_temp_c"] = r1["temp_c"].mean()
        g["d_temp_3h"] = g["temp_c"] - g["temp_c"].rolling("3h").apply(lambda a: a[0], raw=True)
        g["d_alti_3h"] = g["alti"] - g["alti"].rolling("3h").apply(lambda a: a[0], raw=True)
        g["station"] = st
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


def build_weather(dep, wx_dir, tolerance_min=75):
    """dep: DataFrame with columns apt (ICAO), MVT_TIME_UTC (datetime64[us], UTC naive), RUNWAY (string like '25C'). Index-aligned output."""
    wx = add_rolling(load_reports(wx_dir))
    wx_cols = [c for c in wx.columns if c not in ("station", "valid")]
    left = pd.DataFrame({"apt": dep["apt"].astype(str).values, "t": pd.to_datetime(dep["MVT_TIME_UTC"]).astype("datetime64[us]").values,
                         "rwy": dep["RUNWAY"].astype(str).values})
    left["_i"] = np.arange(len(left))
    left = left.sort_values("t")
    right = wx.rename(columns={"station": "apt", "valid": "t"}).sort_values("t")
    m = pd.merge_asof(left, right, on="t", by="apt", direction="backward", tolerance=pd.Timedelta(minutes=tolerance_min))
    m = m.sort_values("_i").reset_index(drop=True)
    out = pd.DataFrame(index=np.arange(len(m)))
    for c in wx_cols:
        out["wx_" + c if not c.startswith(("wx_", "r3_", "r1_", "d_")) else c] = m[c].to_numpy("float32")
    # age of the report used
    # runway-relative wind
    num = pd.to_numeric(m["rwy"].str.extract(r"^(\d+)", expand=False), errors="coerce").to_numpy(dtype=float)
    hdg = num * 10.0
    ang = np.deg2rad(m["drct"].to_numpy(dtype=float) - hdg)
    out["wx_headwind"] = (m["wind_kt"].to_numpy(dtype=float) * np.cos(ang)).astype("float32")
    out["wx_crosswind"] = (m["wind_kt"].to_numpy(dtype=float) * np.abs(np.sin(ang))).astype("float32")
    out["wx_gust_cross"] = (m["gust_kt"].to_numpy(dtype=float) * np.abs(np.sin(ang))).astype("float32")
    out["wx_winddir_sin"] = np.sin(np.deg2rad(m["drct"].to_numpy(dtype=float))).astype("float32")
    out["wx_winddir_cos"] = np.cos(np.deg2rad(m["drct"].to_numpy(dtype=float))).astype("float32")
    out["wx_deice"] = ((m["temp_c"] <= 3) & ((m["spread_c"] <= 3) | (m["wx_snow"] > 0) | (m["wx_fz"] > 0) | (m["r3_precip"] > 0))).astype("float32").to_numpy()
    out.columns = [c if c.startswith("wx_") or c[:3] in ("r3_", "r1_") or c.startswith("d_") else "wx_" + c for c in out.columns]
    return out

"""Rotation matching features: link each departure to the most recent inbound flight of the same operator parked at the same stand.

A late aircraft usually leaves the stand a short turnaround after its inbound flight parks, and inbound in-block times are given in the
test files, so (takeoff - inbound in-block) bounds and informs the taxi-out time.  Uses only arrival rows and the departure's own columns.
"""
import numpy as np, pandas as pd


def build_rotation(df):
    """df: all movements (both phases) with columns PHASE, ADEP, ADES, STAND, AIRCRAFT_OPERATOR_f, AIRCRAFT_TYPE, FLIGHT,
    MVT_TIME_UTC, BLOCK_TIME_UTC, SCHED_TIME_UTC.  Returns a DataFrame aligned to df[df.PHASE=='DEP'] in order (RangeIndex)."""
    dep = df[df.PHASE == "DEP"].reset_index(drop=True)
    arr = df[(df.PHASE == "ARR") & df.BLOCK_TIME_UTC.notna()]
    op = lambda f: f.AIRCRAFT_OPERATOR_f.astype(str).str[:12].values
    fnum = lambda f: pd.to_numeric(f.FLIGHT.astype(str).str.extract(r"(\d+)", expand=False), errors="coerce").values
    pref = lambda f: f.FLIGHT.astype(str).str.extract(r"^([A-Z]+)", expand=False).values
    left = pd.DataFrame({"_i": np.arange(len(dep)), "apt": dep.ADEP.astype(str).values, "stand": dep.STAND.astype(str).values,
                         "op": op(dep), "t": dep.MVT_TIME_UTC.values, "sched_d": dep.SCHED_TIME_UTC.values,
                         "type_d": dep.AIRCRAFT_TYPE.astype(str).values, "fn_d": fnum(dep), "pre_d": pref(dep)})
    right = pd.DataFrame({"apt": arr.ADES.astype(str).values, "stand": arr.STAND.astype(str).values, "op": op(arr),
                          "t": arr.BLOCK_TIME_UTC.values, "land": arr.MVT_TIME_UTC.values, "sched_a": arr.SCHED_TIME_UTC.values,
                          "type_a": arr.AIRCRAFT_TYPE.astype(str).values, "fn_a": fnum(arr), "pre_a": pref(arr)})
    left = left.sort_values("t"); right = right.sort_values("t")
    right["inb"] = right["t"]        # merge_asof consumes the join key, keep a copy
    m = pd.merge_asof(left, right, on="t", by=["apt", "stand", "op"], direction="backward",
                      tolerance=pd.Timedelta(hours=8), suffixes=("", "_r"))
    m = m.sort_values("_i").reset_index(drop=True)
    sec = lambda a, b: (pd.to_datetime(a) - pd.to_datetime(b)).dt.total_seconds().to_numpy("float32")
    R = pd.DataFrame(index=np.arange(len(dep)))
    R["rot_gap"] = sec(m["t"], m["inb"])                       # takeoff minus inbound in-block
    R["rot_land_gap"] = sec(m["t"], m["land"])
    R["rot_plan_turn"] = sec(m["sched_d"], m["sched_a"])       # planned turnaround
    R["rot_inb_late"] = sec(m["inb"], m["sched_a"])            # how late the inbound parked vs its schedule
    R["rot_type_match"] = (m["type_d"] == m["type_a"]).astype("float32").where(m["inb"].notna())
    R["rot_fn_diff"] = (m["fn_d"] - m["fn_a"]).astype("float32")
    R["rot_same_pref"] = (m["pre_d"] == m["pre_a"]).astype("float32").where(m["inb"].notna())
    R["rot_dep_late"] = sec(m["t"], m["sched_d"])               # takeoff vs departure schedule
    return R

def find_wx_dir():
    env = os.environ.get("PRC_WX_DIR")
    if env and (Path(env) / "EGLL.csv").exists():
        return Path(env)
    hits = sorted(Path("/kaggle/input").rglob("EGLL.csv")) if IN_KAGGLE else []
    if hits:
        return hits[0].parent
    raise FileNotFoundError("METAR files not found: attach the dataset sorcererbi/prc-metar-2025-2026 (or set PRC_WX_DIR)")

def add_extra_features(X, df):
    wx_dir = find_wx_dir()
    dep = df[df.PHASE == "DEP"].reset_index(drop=True)
    assert (dep.MVT_ID.to_numpy() == X.MVT_ID.to_numpy()).all()
    small = pd.DataFrame({"apt": dep.ADEP.astype(str).values, "MVT_TIME_UTC": dep.MVT_TIME_UTC.values, "RUNWAY": dep.RUNWAY.astype(str).values})
    W = build_weather(small, wx_dir)
    R = build_rotation(df)
    R["rot_minus_proxy"] = X["g_AOBT"].to_numpy("float32") - R["rot_gap"].to_numpy()
    for c in list(W.columns) + list(R.columns):
        assert c not in X.columns, c
    X = pd.concat([X.reset_index(drop=True), W, R], axis=1)
    log(f"extra features added: {W.shape[1]} weather + {R.shape[1]} rotation; weather coverage {W['wx_wind_kt'].notna().mean():.3f}, rotation coverage {R['rot_gap'].notna().mean():.3f}")
    return X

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
X = add_extra_features(X, df)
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

# ===================== MODEL ENGINES =====================
# Every fit returns (best_iteration, [predictions for each matrix in `preds`], model).
# kind: "reg" (squared error) or "clf" (log-loss probability).
MAXIT = {"catboost": {"reg": 3000, "clf": 2000}, "xgboost": {"reg": 5000, "clf": 3000}, "lightgbm": {"reg": 3000, "clf": 1500}}
if SMOKE:
    MAXIT = {e: {"reg": 40, "clf": 30} for e in MAXIT}
EARLY = 30 if SMOKE else 100

def fit_catboost(kind, Xtr, ytr, Xva, yva, preds, seed, iters):
    from catboost import CatBoostRegressor, CatBoostClassifier, Pool
    p = dict(depth=8, learning_rate=0.11, l2_leaf_reg=6, iterations=iters, random_seed=seed,
             task_type="GPU" if GPU else "CPU", border_count=128, one_hot_max_size=10,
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
    p = dict(device="cuda" if GPU else "cpu", tree_method="hist", learning_rate=0.06, max_depth=9 if kind == "reg" else 8,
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

# ===================== PIPELINE: engine by engine, checkpointed =====================
def elapsed_min():
    return (time.time() - T_START) / 60

CK = OUT / "ckpt"; CK.mkdir(parents=True, exist_ok=True)
SUB_NAME = f"{TEAM}_v{VERSION}.parquet"
seeds = FINAL_SEEDS if not SMOKE else (0,)
Xtr_all = X[TR]; Xrk = X[RK].reset_index(drop=True)
trm = ~Xtr_all.mo.isin(HOLDOUT_MONTHS).to_numpy()
Xt = Xtr_all[trm]; Xv = Xtr_all[~trm]
tt_fold = train_targets(Xt); tv_fold = train_targets(Xv); tt_all = train_targets(Xtr_all)
oof = Xv[["MVT_ID", "y", "apt", "mo", "aobt_missing", "g_AOBT", "g_SCHED", "arv3_minus_T", "is_fill"]].copy().reset_index(drop=True)
comp = Xrk[["MVT_ID", "apt", "aobt_missing", "g_AOBT", "g_SCHED", "arv3_minus_T"]].copy()
BEST_ITERS = {}; DONE = []; SUB_INFO = {}
log(f"validation fold: train {len(Xt):,} rows, hold out {len(Xv):,} rows (months {HOLDOUT_MONTHS}); test {len(Xrk):,}")

def validate_engine(e):
    BEST_ITERS[e] = {}
    for kind_name, (mask_t, yt, kind) in tt_fold.items():
        mask_v, yv, _ = tv_fold[kind_name]
        idx = subsample_idx(mask_t, seed=1)
        t0 = time.time()
        best, (pv,), m = FIT[e](kind, Xt.iloc[idx][FEATS], yt[idx], Xv[mask_v][FEATS], yv[mask_v], [Xv[FEATS]], 0, MAXIT[e][kind])
        BEST_ITERS[e][kind_name] = int(best)
        oof[f"{e}_{kind_name}"] = pv
        oof.to_parquet(CK / "oof_partial.parquet", index=False)
        log(f"validation {e:9s} {kind_name:8s} best_iter {best:5d}  ({time.time()-t0:.0f}s)")
        del m; gc.collect()

def final_engine(e):
    for kind_name, (mask_t, yt, kind) in tt_all.items():
        iters = int(np.ceil(BEST_ITERS[e][kind_name] * 1.1))
        acc = np.zeros(len(Xrk))
        for s in seeds:
            idx = subsample_idx(mask_t, seed=100 + s)
            t0 = time.time()
            _, (pr,), m = FIT[e](kind, Xtr_all.iloc[idx][FEATS], yt[idx], None, None, [Xrk[FEATS]], s, iters)
            acc += pr / len(seeds)
            stem = MODELS / f"{e}_{kind_name}_seed{s}"
            try:
                if e == "catboost": m.save_model(str(stem) + ".cbm")
                elif e == "xgboost": m.save_model(str(stem) + ".json")
                else: m.save_model(str(stem) + ".txt")
            except Exception as ex:
                print("model save failed:", ex)
            log(f"final      {e:9s} {kind_name:8s} seed {s} iters {iters:5d}  ({time.time()-t0:.0f}s)")
            del m; gc.collect()
        comp[f"{e}_{kind_name}"] = acc
        np.save(CK / f"rank_{e}_{kind_name}.npy", acc)

def fit_blend(engs):
    yf = oof.is_fill.to_numpy(); yv = oof.y.to_numpy()
    best_w, best_ll = None, 9e9
    for w in simplex_grid(len(engs), 0.1):
        p = sum(wi * oof[f"{e}_detector"].to_numpy() for wi, e in zip(w, engs))
        ll = logloss(yf, p)
        if ll < best_ll: best_ll, best_w = ll, w
    W_DET = dict(zip(engs, map(float, best_w)))
    P = sum(W_DET[e] * oof[f"{e}_detector"].to_numpy() for e in engs)
    clean = (yf == 0) & (yv <= NORMAL_CAP)
    R_W, n_eng = {}, {}
    for e in engs:
        best = None
        for r in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75):
            n = assemble(oof, P, oof[f"{e}_direct"].to_numpy(), oof[f"{e}_resid"].to_numpy(), r)["n"]
            sc = rmse(yv[clean], n[clean])
            if best is None or sc < best[0]: best = (sc, r, n)
        R_W[e] = best[1]; n_eng[e] = best[2]
    best_w, best_s = None, 9e9
    for w in simplex_grid(len(engs), 0.1):
        n = sum(wi * n_eng[e] for wi, e in zip(w, engs))
        sc = rmse(yv[clean], n[clean])
        if sc < best_s: best_s, best_w = sc, w
    W_NORM = dict(zip(engs, map(float, best_w)))
    n_mix = sum(W_NORM[e] * n_eng[e] for e in engs)
    res = assemble(oof, P, n_mix, np.zeros(len(oof)), 0.0)
    oof["p"] = P; oof["n"] = res["n"]; oof["ev"] = res["ev"]; oof["pred"] = res["pred"]; oof["rule"] = res["rule"]
    e2 = (yv - res["pred"]) ** 2; fin = oof.aobt_missing.to_numpy() == 0; srt = np.sort(e2)[::-1]
    rep = {"engines": list(engs), "weights_detector": W_DET, "weights_normal": W_NORM, "resid_weight": R_W,
           "detector_logloss": best_ll, "ordinary_rows_rmse": best_s,
           "all": float(np.sqrt(e2.mean())), "rows_with_eurocontrol_offblock": float(np.sqrt(e2[fin].mean())),
           "rows_without": float(np.sqrt(e2[~fin].mean())), "excluding_worst_10_rows": float(np.sqrt(srt[10:].sum() / len(e2))),
           "per_month": {int(h): float(np.sqrt(e2[oof.mo.to_numpy() == h].mean())) for h in HOLDOUT_MONTHS},
           "per_airport": oof.assign(e2=e2).groupby("apt").e2.mean().pow(0.5).round(1).to_dict(),
           "per_engine_alone": {}}
    for e in engs:
        one = assemble(oof, oof[f"{e}_detector"].to_numpy(), n_eng[e], np.zeros(len(oof)), 0.0)
        rep["per_engine_alone"][e] = rmse(yv, one["pred"])
    return W_DET, W_NORM, R_W, rep

def write_submission(engs, W_DET, W_NORM, R_W, rep):
    P_rk = sum(W_DET[e] * comp[f"{e}_detector"].to_numpy() for e in engs)
    n_rk = sum(W_NORM[e] * assemble(comp, P_rk, comp[f"{e}_direct"].to_numpy(), comp[f"{e}_resid"].to_numpy(), R_W[e])["n"] for e in engs)
    res = assemble(comp, P_rk, n_rk, np.zeros(len(comp)), 0.0)
    comp["p"] = P_rk; comp["n"] = res["n"]; comp["ev"] = res["ev"]; comp["pred"] = res["pred"]; comp["rule"] = res["rule"]
    comp.to_parquet(OUT / "rank_components.parquet", index=False)
    oof.to_parquet(OUT / "validation_oof.parquet", index=False)
    template = pd.read_parquet(TEMPLATE_FILE); ID, TGT = "MVT_ID_mvt", "TAXITIME_SEC_mvt"
    assert template.columns.tolist() == [ID, TGT]
    pm = pd.Series(comp.pred.to_numpy(), index=comp.MVT_ID.to_numpy()); assert pm.index.is_unique
    sub = template[[ID]].copy(); sub[TGT] = sub[ID].astype("int64").map(pm)
    assert len(sub) == len(template) == 344841 and sub[TGT].notna().all() and np.isfinite(sub[TGT]).all() and (sub[TGT] >= 0).all()
    sub[TGT] = np.rint(sub[TGT]).clip(0, np.iinfo(np.int32).max).astype("int32")
    sub.to_parquet(OUT / SUB_NAME, index=False)
    back = pd.read_parquet(OUT / SUB_NAME)
    assert back.columns.tolist() == [ID, TGT] and back[ID].equals(template[ID]) and len(back) == 344841
    if IN_KAGGLE:
        shutil.copy(OUT / SUB_NAME, BASE / SUB_NAME)
    rep["rules_on_test"] = {k: int(v) for k, v in comp.rule.value_counts().items()}
    rep["elapsed_min"] = round(elapsed_min(), 1)
    json.dump(rep, open(OUT / "validation_report.json", "w"), indent=1, default=float)
    log(f"WROTE {SUB_NAME} using engines {engs}: rows {len(back):,}, mean {back[TGT].mean():.1f}, max {back[TGT].max():,}; rules {rep['rules_on_test']}")

def print_block(rep):
    print("\n================ VALIDATION: Jan+Jul 2025 held out together (uncapped RMSE) ================")
    print(f"  engines in this blend           : {rep['engines']}")
    print(f"  all rows                        : {rep['all']:8.2f}")
    for h, v in rep["per_month"].items(): print(f"  month {h:02d}                        : {v:8.2f}")
    print(f"  rows with Eurocontrol off-block : {rep['rows_with_eurocontrol_offblock']:8.2f}")
    print(f"  excluding worst 10 rows         : {rep['excluding_worst_10_rows']:8.2f}")
    print(f"  ordinary rows (normal model)    : {rep['ordinary_rows_rmse']:8.2f}")
    for e, v in rep["per_engine_alone"].items(): print(f"  {e:9s} alone                 : {v:8.2f}")
    print("  weights detector", rep["weights_detector"], "| normal", rep["weights_normal"], "| residual weight", rep["resid_weight"])
    print("  per airport", rep["per_airport"])
    print("  reference: V7 329.44 | 1-Oct LightGBM version 322.51 (ex-top10 256.37) -> public 290.11")
    print("  note: one fold trained on 10 months, so slightly pessimistic vs the per-month reference numbers")

for e in list(ENGINES):
    if elapsed_min() > GUARD_MIN and DONE:
        log(f"time guard: {elapsed_min():.0f} min elapsed, skipping {e}")
        continue
    try:
        validate_engine(e)
        final_engine(e)
    except Exception as ex:
        print(f"!! engine {e} failed ({type(ex).__name__}: {ex}); dropping it")
        for df_ in (oof, comp):
            df_.drop(columns=[c for c in df_.columns if c.startswith(e + "_")], inplace=True)
        gc.collect()
        continue
    DONE.append(e)
    W_DET, W_NORM, R_W, rep = fit_blend(DONE)
    write_submission(DONE, W_DET, W_NORM, R_W, rep)
    print_block(rep)
    calib = pd.DataFrame({"bin": pd.cut(oof.p, [0, .02, .05, .1, .2, .3, .5, .7, .9, 1.0], include_lowest=True), "p": oof.p, "y": oof.is_fill}) \
              .groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    calib.to_csv(OUT / "detector_calibration.csv")
    SUB_INFO = {"engines": list(DONE), "iterations": BEST_ITERS}
    log(f"checkpoint complete for {e}; {elapsed_min():.0f} min elapsed")
if not DONE:
    raise RuntimeError("no engine completed")

# ===================== PACKAGE =====================
import platform as _pf
cfg = dict(TEAM=TEAM, VERSION=VERSION, HOLDOUT_MONTHS=HOLDOUT_MONTHS, FINAL_SEEDS=FINAL_SEEDS, ENGINES_DONE=DONE, BEST_ITERS=BEST_ITERS,
           GUARD_MIN=GUARD_MIN, NORMAL_CAP=NORMAL_CAP, RESID_GATE=RESID_GATE, ROME_GS_THRESHOLD=ROME_GS_THRESHOLD,
           TIMELINE_PROXY_MIN=TIMELINE_PROXY_MIN, TIMELINE_WEIGHT=TIMELINE_WEIGHT, GPU=GPU, N_GPU=N_GPU, smoke=SMOKE,
           versions=dict(python=_pf.python_version(), pandas=pd.__version__, catboost=cb.__version__, xgboost=xgb.__version__),
           minutes=round(elapsed_min(), 1))
json.dump(cfg, open(OUT / "run_config.json", "w"), indent=1, default=str)
(CK / "oof_partial.parquet").unlink(missing_ok=True)
out_zip = WORK / f"prc_v{VERSION}_outputs.zip"
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.glob("*")):
        if f.is_file(): z.write(f, f.name)
mod_zip = WORK / f"prc_v{VERSION}_models.zip"
with zipfile.ZipFile(mod_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(MODELS.glob("*")): z.write(f, f.name)
log(f"outputs zip {out_zip.stat().st_size/1e6:.1f} MB | models zip {mod_zip.stat().st_size/1e6:.1f} MB")
if IN_KAGGLE:
    shutil.rmtree(MODELS, ignore_errors=True)
    log("Kaggle outputs:", sorted(str(p.relative_to(BASE)) for p in BASE.rglob("*") if p.is_file()))
if IN_COLAB:
    from google.colab import files
    files.download(str(OUT / SUB_NAME)); files.download(str(out_zip))
log("done")
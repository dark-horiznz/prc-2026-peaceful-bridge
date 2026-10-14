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

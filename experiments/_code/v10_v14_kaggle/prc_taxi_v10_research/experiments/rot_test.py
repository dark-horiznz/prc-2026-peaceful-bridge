"""Rotation matching: link each departure to the most recent inbound flight of the same operator parked at the same stand.
Reactionary delays make the off-block time ~ (inbound in-block + minimum turnaround), and inbound in-block times are given in the test files.
Compares LightGBM (same setup as wx_test.py, 60% data) with weather only vs weather + rotation features.
Usage: python experiments/rot_test.py <wx_dir>
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from exp import load_X, CATS, META, BASE_PARAMS, fit_predict
from load import load_all
import weather

t0 = time.time()
X = load_X().reset_index(drop=True)
df = load_all()
dep = df[df.PHASE == "DEP"].reset_index(drop=True)
assert (dep.MVT_ID.to_numpy() == X.MVT_ID.to_numpy()).all()
dep = dep.assign(apt=dep.ADEP.astype(str), RUNWAY=dep.RUNWAY.astype(str))
W = weather.build_weather(dep[["apt", "MVT_TIME_UTC", "RUNWAY"]], sys.argv[1])

# ---- rotation features
arr = df[(df.PHASE == "ARR") & df.BLOCK_TIME_UTC.notna()].copy()
arr["apt"] = arr.ADES.astype(str)
def key(frame, op):
    return frame.AIRCRAFT_OPERATOR_f.astype(str).str[:12]
left = pd.DataFrame({"_i": np.arange(len(dep)), "apt": dep.apt.values, "stand": dep.STAND.astype(str).values,
                     "op": key(dep, 0).values, "t": dep.MVT_TIME_UTC.values, "sched_d": dep.SCHED_TIME_UTC.values,
                     "type_d": dep.AIRCRAFT_TYPE.astype(str).values, "fn_d": pd.to_numeric(dep.FLIGHT.astype(str).str.extract(r"(\d+)", expand=False), errors="coerce").values,
                     "pre_d": dep.FLIGHT.astype(str).str.extract(r"^([A-Z]+)", expand=False).values})
right = pd.DataFrame({"apt": arr.apt.values, "stand": arr.STAND.astype(str).values, "op": key(arr, 0).values,
                      "t": arr.BLOCK_TIME_UTC.values, "land": arr.MVT_TIME_UTC.values, "sched_a": arr.SCHED_TIME_UTC.values,
                      "type_a": arr.AIRCRAFT_TYPE.astype(str).values,
                      "fn_a": pd.to_numeric(arr.FLIGHT.astype(str).str.extract(r"(\d+)", expand=False), errors="coerce").values,
                      "pre_a": arr.FLIGHT.astype(str).str.extract(r"^([A-Z]+)", expand=False).values})
left = left.sort_values("t"); right = right.sort_values("t")
R = pd.DataFrame(index=np.arange(len(dep)))
# merge_asof drops the right 't' (it is the join key) -> redo with explicit copy of the key
right["inb"] = right["t"]
m = pd.merge_asof(left, right, on="t", by=["apt", "stand", "op"], direction="backward", tolerance=pd.Timedelta(hours=8), suffixes=("", "_r"))
m = m.sort_values("_i").reset_index(drop=True)
sec = lambda a, b: (pd.to_datetime(a) - pd.to_datetime(b)).dt.total_seconds().to_numpy("float32")
R["rot_gap"] = sec(m["t"], m["inb"])                       # takeoff minus inbound in-block
R["rot_land_gap"] = sec(m["t"], m["land"])
R["rot_plan_turn"] = sec(m["sched_d"], m["sched_a"])       # planned turnaround
R["rot_inb_late"] = sec(m["inb"], m["sched_a"])            # how late the inbound parked vs its schedule
R["rot_type_match"] = (m["type_d"] == m["type_a"]).astype("float32").where(m["inb"].notna())
R["rot_fn_diff"] = (m["fn_d"] - m["fn_a"]).astype("float32")
R["rot_same_pref"] = (m["pre_d"] == m["pre_a"]).astype("float32").where(m["inb"].notna())
ga = X["g_AOBT"].to_numpy("float32")
R["rot_minus_proxy"] = (ga - R["rot_gap"].to_numpy())      # inbound in-block vs NM off-block estimate: implied turnaround
R["rot_dep_late"] = sec(m["t"], m["sched_d"])               # takeoff vs departure schedule (delay proxy), for interaction
# any-operator fallback (the existing st_arr_gap1 feature already covers it)
cov = R.rot_gap.notna().mean()
print(f"rotation features built in {time.time()-t0:.0f}s; share of departures with a same-operator inbound at the same stand within 8h: {cov:.3f}")
XW = pd.concat([X, W, R], axis=1); XW["mo"] = (XW.period % 100).astype(int)
tr_all = XW[XW.split == "train"].copy(); tr_all["is_fill"] = ((tr_all.y - tr_all.g_SCHED).abs() <= 10).astype(int)
HOLD = (1, 7); trm = ~tr_all.mo.isin(HOLD)
tr = tr_all[trm & (tr_all.is_fill == 0)].sample(frac=0.6, random_state=0)
va = tr_all[~trm]; ordv = ((va.is_fill == 0) & (va.y <= 7200)).values
base = [c for c in X.columns if c not in META + ["mo", "fill", "is_fill"]]
WXC, ROT = list(W.columns), list(R.columns)
P = dict(BASE_PARAMS, learning_rate=0.08, num_threads=10)
preds = {}
for name, feats in [("weather_only", base + WXC), ("weather+rotation", base + WXC + ROT)]:
    t1 = time.time()
    mdl, p = fit_predict(tr[feats], tr.y.clip(0, 7200).values, va[feats], P, 900, CATS)
    preds[name] = p
    r = float(np.sqrt(((va.y.values - p) ** 2)[ordv].mean()))
    print(f"RESULT {name:18s} ordinary-row RMSE {r:.3f}  ({time.time()-t1:.0f}s)", flush=True)
    if name == "weather+rotation":
        imp = pd.Series(mdl.feature_importance("gain"), index=mdl.feature_name()).sort_values(ascending=False); imp /= imp.sum()
        print("rotation features gain share:", {k: round(float(imp[k]), 4) for k in ROT}, " total", round(float(imp[ROT].sum()), 4))
y = va.y.values; ea = (y - preds["weather_only"]) ** 2; eb = (y - preds["weather+rotation"]) ** 2
out = va.assign(ea=ea, eb=eb, has=R.loc[va.index, "rot_gap"].notna().values, rg=R.loc[va.index, "rot_gap"].values)[ordv]
print(f"ordinary rows: {np.sqrt(out.ea.mean()):.2f} -> {np.sqrt(out.eb.mean()):.2f}  ({100*(1-np.sqrt(out.eb.mean()/out.ea.mean())):.2f}% RMSE)")
bk = pd.cut(out.g_SCHED, [-1e9, 1800, 3600, 7200, 1e9], labels=["<30m", "30-60m", "1-2h", ">2h"])
print(out.groupby([bk, "has"], observed=True).apply(lambda g: pd.Series({"rows": len(g), "base": np.sqrt(g.ea.mean()), "rotation": np.sqrt(g.eb.mean())})).round(1).to_string())
print("by airport:"); print(out.groupby("apt").apply(lambda g: pd.Series({"rows": len(g), "has_inbound": g.has.mean(), "base": np.sqrt(g.ea.mean()), "rotation": np.sqrt(g.eb.mean())})).round(2).to_string())

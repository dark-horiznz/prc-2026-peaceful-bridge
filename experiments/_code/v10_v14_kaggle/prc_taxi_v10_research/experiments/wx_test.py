"""Does public METAR weather improve the normal-taxi model?  Same LightGBM, same rows, with and without wx_* features.
Fold: Jan+Jul 2025 held out together (as in the Kaggle fast run). Target: taxi time of rows whose off-block is not a schedule copy, capped at 7200 s.
Run from the research folder with PRC_ROOT set (see README):  python experiments/wx_test.py <wx_dir>
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from exp import load_X, CATS, META, BASE_PARAMS, fit_predict
from load import load_all
import weather

WX_DIR = sys.argv[1]
SUB = float(os.environ.get("WX_SUB", "0.6"))
ROUNDS = int(os.environ.get("WX_ROUNDS", "900"))
t0 = time.time()
X = load_X().reset_index(drop=True)
df = load_all()
dep = df[df.PHASE == "DEP"].reset_index(drop=True)
assert (dep.MVT_ID.to_numpy() == X.MVT_ID.to_numpy()).all()
dep = dep.assign(apt=dep.ADEP.astype(str), RUNWAY=dep.RUNWAY.astype(str))
W = weather.build_weather(dep[["apt", "MVT_TIME_UTC", "RUNWAY"]], WX_DIR)
assert len(W) == len(X)
print(f"weather features: {W.shape[1]}  built in {time.time()-t0:.0f}s")
cov = pd.DataFrame({"apt": X.apt, "mo": X.period, "has": W["wx_wind_kt"].notna()})
print("coverage (share of departures with a report <= 75 min old), by month:", cov.groupby("period" if False else "mo").has.mean().round(3).to_dict())
print("coverage by airport:", cov.groupby("apt").has.mean().round(3).to_dict())
WXC = list(W.columns)
XW = pd.concat([X, W], axis=1)
XW["mo"] = (XW.period % 100).astype(int)
tr_all = XW[XW.split == "train"].copy()
HOLD = (1, 7)
trm = ~tr_all.mo.isin(HOLD)
tr_all["is_fill"] = ((tr_all.y - tr_all.g_SCHED).abs() <= 10).astype(int)
tr = tr_all[trm & (tr_all.is_fill == 0)].sample(frac=SUB, random_state=0)
va = tr_all[~trm]
ordv = (va.is_fill == 0) & (va.y <= 7200)
base_feats = [c for c in X.columns if c not in META + ["mo", "fill", "is_fill"] and c in tr_all.columns]
base_feats = [c for c in base_feats if c not in WXC]
P = dict(BASE_PARAMS, learning_rate=0.08, num_threads=10)
res = {}
for name, feats in [("baseline", base_feats), ("with_weather", base_feats + WXC)]:
    t1 = time.time()
    m, p = fit_predict(tr[feats], tr.y.clip(0, 7200).values, va[feats], P, ROUNDS, CATS)
    e2 = (va.y.values - p) ** 2
    r = float(np.sqrt(e2[ordv.values].mean()))
    res[name] = {"pred": p, "rmse_ordinary": r}
    print(f"{name:13s} ordinary-row RMSE {r:.3f}   ({time.time()-t1:.0f}s)", flush=True)
    if name == "with_weather":
        imp = pd.Series(m.feature_importance("gain"), index=m.feature_name()).sort_values(ascending=False)
        imp = imp / imp.sum()
        print("weather features in top 40 by gain:", {k: round(float(v), 4) for k, v in imp.head(40).items() if k in WXC})
        print("total gain share of weather features:", round(float(imp[[c for c in WXC if c in imp.index]].sum()), 4))
a, b = res["baseline"]["pred"], res["with_weather"]["pred"]
y = va.y.values
ea, eb = (y - a) ** 2, (y - b) ** 2
o = ordv.values
print(f"\nordinary rows: baseline {np.sqrt(ea[o].mean()):.2f} -> with weather {np.sqrt(eb[o].mean()):.2f}  ({100*(1-np.sqrt(eb[o].mean())/np.sqrt(ea[o].mean())):.2f}% RMSE, {100*(1-eb[o].mean()/ea[o].mean()):.2f}% MSE)")
out = va.assign(ea=ea, eb=eb)[o]
for mth in HOLD:
    k = out.mo == mth
    print(f"  month {mth:02d}: {np.sqrt(out.ea[k].mean()):.2f} -> {np.sqrt(out.eb[k].mean()):.2f}")
print("by airport:")
print(out.groupby("apt").apply(lambda g: pd.Series({"rows": len(g), "base": np.sqrt(g.ea.mean()), "weather": np.sqrt(g.eb.mean()), "gain_%": 100 * (1 - np.sqrt(g.eb.mean() / g.ea.mean()))})).round(2).to_string())
bk = pd.cut(out.g_SCHED, [-1e9, 1800, 3600, 7200, 1e9], labels=["<30m", "30-60m", "1-2h", ">2h"])
print("by delay:")
print(out.groupby(bk, observed=True).apply(lambda g: pd.Series({"rows": len(g), "base": np.sqrt(g.ea.mean()), "weather": np.sqrt(g.eb.mean()), "gain_%": 100 * (1 - np.sqrt(g.eb.mean() / g.ea.mean()))})).round(2).to_string())
for flag in ["wx_ts", "wx_snow", "wx_fz", "wx_fog", "wx_low_vis_proc", "wx_deice"]:
    if flag in out.columns:
        k = out[flag] > 0
        if k.sum() > 200:
            print(f"  when {flag}: rows {int(k.sum())}  base {np.sqrt(out.ea[k].mean()):.1f} -> {np.sqrt(out.eb[k].mean()):.1f}")
json.dump({"baseline": res["baseline"]["rmse_ordinary"], "with_weather": res["with_weather"]["rmse_ordinary"]}, open("wx_test_result.json", "w"))
print(f"total time {time.time()-t0:.0f}s")

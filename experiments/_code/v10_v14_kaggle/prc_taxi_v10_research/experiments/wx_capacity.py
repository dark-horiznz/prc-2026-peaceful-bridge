"""Is there headroom from more data / more capacity (slower, bigger trees)?  Same weather-augmented features, same fold as wx_test.py.
Configs run one after the other; results appended to wx_capacity.log lines.  Usage: python experiments/wx_capacity.py <wx_dir>
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from exp import load_X, CATS, META, BASE_PARAMS, fit_predict
from load import load_all
import weather

X = load_X().reset_index(drop=True)
df = load_all(); dep = df[df.PHASE == "DEP"].reset_index(drop=True)
assert (dep.MVT_ID.to_numpy() == X.MVT_ID.to_numpy()).all()
dep = dep.assign(apt=dep.ADEP.astype(str), RUNWAY=dep.RUNWAY.astype(str))
W = weather.build_weather(dep[["apt", "MVT_TIME_UTC", "RUNWAY"]], sys.argv[1])
XW = pd.concat([X, W], axis=1); XW["mo"] = (XW.period % 100).astype(int)
tr_all = XW[XW.split == "train"].copy(); tr_all["is_fill"] = ((tr_all.y - tr_all.g_SCHED).abs() <= 10).astype(int)
HOLD = (1, 7); trm = ~tr_all.mo.isin(HOLD)
va = tr_all[~trm]; ordv = ((va.is_fill == 0) & (va.y <= 7200)).values
feats = [c for c in X.columns if c not in META + ["mo", "fill", "is_fill"]] + list(W.columns)
base = tr_all[trm & (tr_all.is_fill == 0)]
configs = [
    ("100% data, lr .08, 900 rounds, 255 leaves", 1.0, dict(learning_rate=0.08), 900),
    ("100% data, lr .04, 2500 rounds, 511 leaves, min_data 50", 1.0, dict(learning_rate=0.04, num_leaves=511, min_data_in_leaf=50), 2500),
]
for name, sub, extra, rounds in configs:
    t0 = time.time()
    tr = base if sub >= 1 else base.sample(frac=sub, random_state=0)
    P = dict(BASE_PARAMS, num_threads=10, **extra)
    m, p = fit_predict(tr[feats], tr.y.clip(0, 7200).values, va[feats], P, rounds, CATS)
    r = float(np.sqrt(((va.y.values - p) ** 2)[ordv].mean()))
    print(f"RESULT {name}: ordinary-row RMSE {r:.3f}  ({time.time()-t0:.0f}s)", flush=True)
print("reference from wx_test: 60% data, lr .08, 900 rounds: with weather 230.584 (baseline without weather 232.105)")

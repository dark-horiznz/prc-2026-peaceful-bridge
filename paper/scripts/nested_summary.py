"""Gains of the later gates under the standard and the nested protocol, with paired day-bootstrap intervals.
usage: python nested_summary.py <experiments dir>   -> out/nested.json"""
import glob, json, os, sys
import numpy as np, pandas as pd
E = sys.argv[1]; PW = os.environ["PRC_WORK"]
M = pd.read_parquet(f"{PW}/final/movements.parquet", columns=["MVT_ID", "PHASE", "split", "ADEP", "MVT_TIME_UTC"]); M = M[(M.PHASE == "DEP") & (M.split == "train")].set_index("MVT_ID")
L = {p: pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{E}/work/nested_gates/{p}_*.parquet"))]).set_index("MVT_ID") for p in ("standard", "nested")}
ids = L["standard"].index; L["nested"] = L["nested"].reindex(ids); assert len(ids) == 2085047 and L["nested"].y.notna().all() and np.allclose(L["standard"].before, L["nested"].before)
M = M.reindex(ids); day = pd.factorize(M.MVT_TIME_UTC.dt.strftime("%m-%d"))[0]; nr = (M.ADEP.astype(str) != "LIRF").to_numpy(); y = L["standard"].y.to_numpy(float)
nd = day.max() + 1; W = np.stack([np.bincount(b, minlength=nd) for b in np.random.default_rng(2026).integers(0, nd, (4000, nd))]).astype(float)
def boot(v, k):
    a = W @ np.bincount(day, k * (v - y) ** 2, nd); return np.sqrt(a / (W @ np.bincount(day, k.astype(float), nd)))
def gain(a, b, k): r = lambda v: np.sqrt(np.mean((v - y)[k] ** 2)); return r(a) - r(b), boot(a, k) - boot(b, k)
out = {}
steps = {"G4 posterior": ("posterior", "before"), "G4 error-variance": ("wls", "before"), "G4 mean": ("mean", "before"), "G5": ("g5", "wls")}
for p in L: L[p]["mean"] = 0.5 * L[p].posterior + 0.5 * L[p].wls
for s, (a, b) in steps.items():
    out[s] = {}
    for sc, k in (("all", np.ones(len(y), bool)), ("nonrome", nr)):
        g = {p: gain(L[p][a].to_numpy(float), L[p][b].to_numpy(float), k) for p in L}; q = lambda z: [float(np.quantile(z, .025)), float(np.quantile(z, .975))]
        out[s][sc] = {p: dict(delta=float(g[p][0]), ci=q(g[p][1])) for p in L}; out[s][sc]["difference"] = dict(delta=float(g["nested"][0] - g["standard"][0]), ci=q(g["nested"][1] - g["standard"][1]))
r = lambda v, k=slice(None): float(np.sqrt(np.mean((v - y)[k] ** 2)))
out["input_rmse"] = r(L["standard"].before.to_numpy()); json.dump(out, open(f"{E}/out/nested.json", "w"), indent=1)
for s in steps:
    for sc in ("all", "nonrome"): print(f"{s:18s} {sc:8s}", {p: (round(v["delta"], 2), [round(x, 2) for x in v["ci"]]) for p, v in out[s][sc].items()})
print(out["input_rmse"])

"""Weight / gate scan of the trajectory patch on the final pipeline's 2025 out-of-fold prediction, pooled over held-out month
pairs (each pair's candidate fitted without its months).  usage: python traj_weight_scan.py <pair>=<candidates.parquet> ..."""
import sys
import numpy as np, pandas as pd

PW = "<work_root>"; FZ = "research_goal220_2026_10_07/data"
P = pd.read_parquet(f"{PW}/F_val_prestack.parquet"); C = pd.read_parquet(f"{PW}/stack_jj/cv_oof.parquet")
H = pd.read_parquet(f"{FZ}/frozen_validation/F_heads.parquet", columns=["MVT_ID", "p", "n", "override"])
D = P.merge(C, on="MVT_ID").merge(H, on="MVT_ID")
pred = D.final.to_numpy(); mv = (D.apt != "LIRF").to_numpy() & (pred <= 3000)
s = pred.copy(); s[mv] = np.maximum(pred[mv] + 0.5 * D["corr"].to_numpy()[mv], 0); D["sys"] = s
parts = []
for a in sys.argv[1:]:
    key, path = a.split("="); pair = [int(x) for x in key.split("-")]
    parts.append(D[D.mo.isin(pair)].merge(pd.read_parquet(path)[["MVT_ID", "candidate"]], on="MVT_ID", how="left").assign(pair=key))
d = pd.concat(parts, ignore_index=True)
y = d.y.to_numpy(float); b = d.sys.to_numpy(); c = d.candidate.to_numpy(); p = d.p.to_numpy(); n = d.n.to_numpy(); ov = d.override.to_numpy(bool)
e0 = (b - y) ** 2
rows = []
for pmax in [0.05, 0.2]:
    for clip in [900, 1800]:
        for w in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
            el = np.isfinite(c) & (p <= pmax) & (n <= 3000) & (b <= 3000) & ~ov
            new = b.copy(); new[el] = np.maximum(b[el] + w * (1 - p[el]) * np.clip(c[el] - n[el], -clip, clip), 0); e1 = (new - y) ** 2
            r = {"pmax": pmax, "clip": clip, "w": w, "pooled_gain_pct": 100 * (1 - e1.sum() / e0.sum())}
            for k, g in d.groupby("pair").groups.items():
                r[f"dRMSE_{k}"] = np.sqrt(e1[g].mean()) - np.sqrt(e0[g].mean())
            r["months_improved"] = sum(np.sqrt(e1[(d.mo == mo).to_numpy()].mean()) < np.sqrt(e0[(d.mo == mo).to_numpy()].mean()) for mo in d.mo.unique())
            rows.append(r)
print(pd.DataFrame(rows).round(3).to_string(index=False)); print("months:", sorted(d.mo.unique()))

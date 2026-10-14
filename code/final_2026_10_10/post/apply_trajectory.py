"""Raw-trajectory normal-taxi patch, applied after the stacker and before the rule steps.
pred += w * (1 - p) * clip(candidate - n, -900, 900) on departures with a usable own-aircraft ADS-B sequence, schedule-copy
probability p <= 0.2, normal branch n <= 3000 s, prediction <= 3000 s and no override rule; floored at 0.  w = 0.3.
2025 validation on the final pipeline (month pairs held out, trajectory models fitted without them; w and the p gate chosen
once on the pooled pairs, traj_weight_scan.py; CNN on all usable rows): Jan+Jul 290.95 -> 290.60, Feb+Jun 264.06 -> 263.01, Apr+Oct 180.61 -> 179.42;
every one of the six months improves.
usage: python apply_trajectory.py <rank_post.parquet> <system_pred.parquet> <traj_rank.parquet[,traj_rank_s1.parquet,...]> <out.parquet>
Several candidate files (seeds of the trajectory head) are averaged."""
import sys
import numpy as np, pandas as pd
W, PMAX = 0.3, 0.2
C = pd.read_parquet(sys.argv[1], columns=["MVT_ID", "p", "n", "override"]); S = pd.read_parquet(sys.argv[2])
Ts = [pd.read_parquet(f).set_index("MVT_ID").candidate for f in sys.argv[3].split(",")]
assert all(t.index.is_unique and t.index.equals(Ts[0].index) for t in Ts)
T = pd.concat(Ts, axis=1).mean(axis=1).rename("candidate").reset_index()
d = S.merge(C, on="MVT_ID", how="left").merge(T, on="MVT_ID", how="left"); assert len(d) == len(S) and d.p.notna().all()
pred, p, n, cand = d.pred.to_numpy(float), d.p.to_numpy(float), d.n.to_numpy(float), d.candidate.to_numpy(float)
elig = np.isfinite(cand) & (p <= PMAX) & (n <= 3000) & (pred <= 3000) & ~d.override.astype(bool).to_numpy()
delta = np.where(elig, W * (1 - p) * np.clip(np.nan_to_num(cand) - n, -900, 900), 0.0)
out = S.copy(); out["pred"] = np.maximum(pred + delta, 0); out.to_parquet(sys.argv[4], index=False)
print(f"trajectory patch on {elig.mean():.3f} of rows ({elig.sum():,}); mean shift {delta[elig].mean():+.2f} s, "
      f"RMS {np.sqrt(np.mean(delta[elig] ** 2)):.1f} s")

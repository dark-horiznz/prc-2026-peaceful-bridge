"""Step B15: stronger learned corrections, the same change on every month (final file).

The same chain B3-B12 run with stronger learned corrections - Kumo heads 0.6 instead of 0.4 (KUMO_W), neighbour-aggregate
stacker 0.75 instead of 0.5 (STACK_W), meta-corrector short / long weights 1.4 / 0.84 instead of 1.0 / 0.6 (META_W, META_WL) -
gives the "strong" output (stored component weights/predictions/final/strong_level_out.parquet; regenerate with
KUMO_W=0.6 STACK_W=0.75 META_W=1.4 META_WL=0.84 python main_final.py --until B12, then copy
work/final/submission/level_out.parquet). The default run (B12 output) reproduces the production file exactly.

Evidence: on the 2026 public rows (January + July, exact error products of the scored uploads, see generation_blend.py) the
version-history steps that added or retrained these components all want more of themselves (meta-corrector steps +0.36 ..
+0.81, Kumo-blend step +1.0, stacker step +0.47); the part of strong - default that earlier uploads span has optimal step
0.55, and the part they do not span, uploaded as v49 (step 0.4), has optimal step 0.44. On 2025, month held out, the meta part
alone at about half strength helps February + June outside LIRF (-0.98 February, mostly LTFM snow days; -0.07 June) and hurts
LIRF in June. The final file therefore gets out = B13 output + 0.5 * (strong - default) on every month (--all-months), outside
LIRF. The leaderboard-weighted generation blend (B14) is NOT part of the final file: the organisers rank the final on February /
June and compare with January / July, so every month gets the same model.

usage: python strong_feb_jun.py <b13_out.parquet> <default level_out.parquet> <strong level_out.parquet>
                                <public ranking.parquet> <final ranking.parquet> <final_out.parquet> [--tau 0.5] [--all-months]
"""
import sys, json, argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for a in ["b14", "default", "strong", "rank_pub", "rank_fin", "out"]:
    ap.add_argument(a)
ap.add_argument("--tau", type=float, default=0.5)
ap.add_argument("--all-months", action="store_true", help="apply to January / July rows too (same model on every month)")
args = ap.parse_args()
K, Y = "MVT_ID_mvt", "TAXITIME_SEC_mvt"
F = pd.read_parquet(args.b14)
n = pd.read_parquet(args.default).rename(columns={Y: "n"}); s = pd.read_parquet(args.strong).rename(columns={Y: "s"})
fr = pd.read_parquet(args.rank_fin, columns=[K, "ADEP_mvt", "PHASE_mvt"]); fr = fr[fr.PHASE_mvt == "DEP"][[K, "ADEP_mvt"]]
X = F.merge(n, on=K, how="left").merge(s, on=K, how="left").merge(fr, on=K, how="left")
assert len(X) == len(F) and X[["n", "s"]].notna().all().all()
pr = pd.read_parquet(args.rank_pub, columns=[K, "PHASE_mvt"]); jj = X[K].isin(pr[pr.PHASE_mvt == "DEP"][K]).to_numpy()
m = (np.ones(len(X), bool) if args.all_months else ~jj) & (X.ADEP_mvt.astype(str).to_numpy() != "LIRF")
cur = X[Y].to_numpy(float); new = cur.copy()
new[m] = np.maximum(np.round(cur[m] + args.tau * (X.s.to_numpy(float)[m] - X.n.to_numpy(float)[m])), 0)
out = F[[K]].copy(); out[Y] = new.astype("int32"); out.to_parquet(args.out, index=False)
print(json.dumps({"tau": args.tau, "rows_changed": int((new != cur).sum()), "all_months": args.all_months, "jan_jul_changed": int((new[jj] != cur[jj]).sum()),
                  "feb_jun_rms_change": round(float(np.sqrt(np.mean((new[~jj] - cur[~jj]) ** 2))), 2)}, indent=1))

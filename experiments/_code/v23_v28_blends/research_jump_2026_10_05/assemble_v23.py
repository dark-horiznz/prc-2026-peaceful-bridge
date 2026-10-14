"""Assemble a submission from the new system D (post_v23.py output) and the three systems of v22 (A = v18, B = v19 base + Rome,
C = v21 base + Rome), then the Rome tail patch, the LIRF arrival rule and the published-mean level calibration.

usage: python assemble_v23.py <post_dir> <tag> <out.parquet> [--weights wA wB wC wD] [--none-weights wA wB wC wD]
Weights default to the Jan+Jul 2025 validation optimum (plain RMSE, simplex grid 0.1), searched separately for
 (i) rows with ADS-B/OPDI evidence or at Rome and (ii) the remaining rows (no evidence, other airports).
Special rows: the 22 v14 Rome hedge rows keep their v14 values in every system before blending; afterwards
tail_patch.py (Rome no-NM gap 14.4-25k) DELIBERATELY replaces the 16 hedge rows inside that gap range (2025 OOF: head beats
the v14 band x cross hedge there, see tail/tail_patch.py), then post_lirf_arrival.py and apply_level.py run in that order.
"""
import os, sys, argparse, subprocess, itertools
import numpy as np, pandas as pd

ROOT = "<project_root>"
PY = ROOT + "/.venv/bin/python"
R = "<scratch>"
S = R + "3372f966-b6bd-402f-aff5-f84edaca1651/scratchpad/"
P3 = R + "83432f18-1b60-4ae6-8e20-7e603dde2c40/scratchpad/"
FEAT = R + "6374282e-a56e-4c46-b540-df32154fdb80/scratchpad/adsb_full/features_425_v2.parquet"   # same file as post_v23.py
CAND = ROOT + "/research_leaps_2026_10_04/candidates/"
R3 = ROOT + "/research_leaps_2026_10_04/analysis/round3/"
ap = argparse.ArgumentParser()
ap.add_argument("post_dir"); ap.add_argument("tag"); ap.add_argument("out")
ap.add_argument("--weights", nargs="+", type=float); ap.add_argument("--none-weights", nargs="+", type=float)
ap.add_argument("--extra", nargs=2, action="append", default=[], metavar=("POST_DIR", "TAG"), help="additional system(s) E, F, ... from post_v23.py")
ap.add_argument("--no-level", action="store_true"); ap.add_argument("--no-tail", action="store_true")
args = ap.parse_args()
tmp = os.path.dirname(os.path.abspath(args.out)) + f"/_tmp_{args.tag}"
os.makedirs(tmp, exist_ok=True)

# ---------------- validation (Jan+Jul 2025)
def vload(path, name):
    return pd.read_parquet(path)[["MVT_ID", "y", "final"]].rename(columns={"final": name})
V = vload(P3 + "wrapper_test2/base_round3_val.parquet", "A").merge(vload(S + "v19romer3/base_round3_val.parquet", "B")[["MVT_ID", "B"]], on="MVT_ID") \
    .merge(vload(S + "v21romer3/base_round3_val.parquet", "C")[["MVT_ID", "C"]], on="MVT_ID")
Dv = pd.read_parquet(f"{args.post_dir}/val_{args.tag}.parquet")
Dv = Dv[Dv.mo.isin([1, 7])][["MVT_ID", "final", "apt", "mo"]].rename(columns={"final": "D"})
V = V.merge(Dv, on="MVT_ID", how="inner")
NAMES = list("ABCD")
for (pdir, ptag), nm in zip(args.extra, "EFGH"):
    Ev = pd.read_parquet(f"{pdir}/val_{ptag}.parquet"); Ev = Ev[Ev.mo.isin([1, 7])][["MVT_ID", "final"]].rename(columns={"final": nm})
    V = V.merge(Ev, on="MVT_ID", how="inner"); NAMES.append(nm)
print("validation rows with all systems:", len(V), NAMES)
F = pd.read_parquet(FEAT, columns=["MVT_ID", "split", "t_takeoff", "partial"])
O = pd.concat([pd.read_parquet(P3 + f"opdi/match_{y}n.parquet", columns=["MVT_ID", "o_taxi_grd1", "o_taxi_twy1"]) for y in (2025, 2026)]).drop_duplicates("MVT_ID")
F = F.merge(O, on="MVT_ID", how="left")
F["ev"] = (F.t_takeoff.notna() | (F.partial == 1) | F.o_taxi_grd1.notna() | F.o_taxi_twy1.notna())
V = V.merge(F[["MVT_ID", "ev"]], on="MVT_ID", how="left")
y = V.y.to_numpy(); jan = (V.mo == 1).to_numpy()
grp_none = (~V.ev.fillna(False).to_numpy()) & (V.apt.astype(str).to_numpy() != "LIRF")
M = np.vstack([V[k].to_numpy() for k in NAMES])
def rmse(p, m=None):
    e = (p - y) ** 2; m = np.ones(len(y), bool) if m is None else m; return np.sqrt(e[m].mean())
for k in NAMES:
    p = V[k].to_numpy(); print(f"  {k}: Jan+Jul {rmse(p):.2f} (Jan {rmse(p, jan):.2f}, Jul {rmse(p, ~jan):.2f}) | evidence/Rome rows {rmse(p, ~grp_none):.2f} | none rows {rmse(p, grp_none):.2f}")
grid = [np.array(w) / 10 for w in itertools.product(range(11), repeat=len(NAMES)) if sum(w) == 10]
def best(mask):
    sse = lambda w: (((w @ M[:, mask]) - y[mask]) ** 2).sum()
    wb = min(grid, key=sse)
    wj = min(grid, key=lambda w: (((w @ M[:, mask & jan]) - y[mask & jan]) ** 2).sum())
    wl = min(grid, key=lambda w: (((w @ M[:, mask & ~jan]) - y[mask & ~jan]) ** 2).sum())
    return wb, wj, wl
wE, wEj, wEl = best(~grp_none); wN, wNj, wNl = best(grp_none)
print(f"evidence/Rome weights {NAMES}: all", wE, "| Jan only", wEj, "| Jul only", wEl)
print(f"none-group weights    {NAMES}: all", wN, "| Jan only", wNj, "| Jul only", wNl)
# honest cross-month check: Jan scored with Jul-selected weights and vice versa (weights per group)
xm = np.where(jan, np.where(grp_none, wNl @ M, wEl @ M), np.where(grp_none, wNj @ M, wEj @ M))
v22s = np.where(grp_none, M[0], 0.3 * M[0] + 0.3 * M[1] + 0.4 * M[2])
print(f"cross-month selected blend {rmse(xm):.2f} vs v22-style {rmse(v22s):.2f} vs D alone {rmse(M[3]):.2f}")
if args.weights: wE = np.array(args.weights)
if args.none_weights: wN = np.array(args.none_weights)
bl = np.where(grp_none, wN @ M, wE @ M)
print(f"blend validation: Jan+Jul {rmse(bl):.2f} (Jan {rmse(bl, jan):.2f} Jul {rmse(bl, ~jan):.2f}); v22-style (A/B/C .3/.3/.4, none->A) "
      f"{rmse(np.where(grp_none, M[0], 0.3 * M[0] + 0.3 * M[1] + 0.4 * M[2])):.2f}; weights used E={wE} N={wN}")

# ---------------- ranking
tpl = pd.read_parquet(CAND + "peaceful-bridge_v18.parquet")
ids = tpl.MVT_ID_mvt.astype("int64")
def rk(path):
    d = pd.read_parquet(path); return d.set_index(d.MVT_ID_mvt.astype("int64")).TAXITIME_SEC_mvt.loc[ids].to_numpy().astype(float)
RA, RB, RC = rk(CAND + "peaceful-bridge_v18.parquet"), rk(CAND + "component_v19base_rome_r3_UNSUBMITTED.parquet"), rk(CAND + "component_v21base_rome_r3_UNSUBMITTED.parquet")
Dr = pd.read_parquet(f"{args.post_dir}/rank_{args.tag}.parquet").set_index("MVT_ID").pred.loc[ids].to_numpy().astype(float)
v13 = pd.read_parquet("<downloads>/peaceful-bridge_v13.parquet"); v14 = pd.read_parquet("<downloads>/peaceful-bridge_v14.parquet")
assert v14.MVT_ID_mvt.astype("int64").equals(ids)
hedge = (v13.TAXITIME_SEC_mvt != v14.TAXITIME_SEC_mvt).to_numpy(); assert hedge.sum() == 22
Dr[hedge] = v14.TAXITIME_SEC_mvt.to_numpy()[hedge]
Ft = F[F.split == "rank"].set_index("MVT_ID").ev.reindex(ids).fillna(False).to_numpy()
A_ = pd.read_parquet("<scratch>", columns=["MVT_ID", "ADEP"]).set_index("MVT_ID").ADEP.astype(str)
rome_t = (A_.reindex(ids).to_numpy() == "LIRF")
none_t = ~Ft & ~rome_t
EXTRA = []
for pdir, ptag in args.extra:
    Er = pd.read_parquet(f"{pdir}/rank_{ptag}.parquet").set_index("MVT_ID").pred.loc[ids].to_numpy().astype(float); Er[hedge] = v14.TAXITIME_SEC_mvt.to_numpy()[hedge]; EXTRA.append(Er)
MT = np.vstack([RA, RB, RC, Dr] + EXTRA)
fin = np.where(none_t, wN @ MT, wE @ MT)
print(f"ranking: none-group rows {none_t.sum():,}; RMS diff blend vs D {np.sqrt(((fin - Dr) ** 2).mean()):.1f}, vs v22-style "
      f"{np.sqrt(((fin - np.where(none_t, RA, .3 * RA + .3 * RB + .4 * RC)) ** 2).mean()):.1f}")
out = tpl.copy(); out["TAXITIME_SEC_mvt"] = np.maximum(np.round(fin), 0).astype("int32")
f0 = f"{tmp}/blend.parquet"; out.to_parquet(f0, index=False)
cur = f0
if not args.no_tail:
    subprocess.run([PY, ROOT + "/research_jump_2026_10_05/tail/tail_patch.py", cur, f"{tmp}/tail.parquet"], check=True, stdout=subprocess.DEVNULL); cur = f"{tmp}/tail.parquet"
subprocess.run([PY, R3 + "post_lirf_arrival.py", cur, f"{tmp}/arr.parquet"], check=True); cur = f"{tmp}/arr.parquet"
if not args.no_level:
    subprocess.run([PY, R3 + "apply_level.py", cur, P3 + "ec/taxi_out_additional_time_2025.csv", P3 + "ec/taxi_out_additional_time_2026.csv", f"{tmp}/lvl.parquet"], check=True)
    cur = f"{tmp}/lvl.parquet"
res = pd.read_parquet(cur)
assert len(res) == 344841 and res.MVT_ID_mvt.equals(tpl.MVT_ID_mvt) and res.notna().all().all() and (res.TAXITIME_SEC_mvt >= 0).all()
res.to_parquet(args.out, index=False)
v22 = pd.read_parquet("<downloads>/peaceful-bridge_v22.parquet").set_index("MVT_ID_mvt").TAXITIME_SEC_mvt.loc[res.MVT_ID_mvt].to_numpy()
d = res.TAXITIME_SEC_mvt.to_numpy() - v22
print(f"wrote {args.out}: vs v22 RMS diff {np.sqrt((d ** 2).mean()):.1f} s, mean {d.mean():+.2f}, rows |diff|>300 s: {(np.abs(d) > 300).sum()}")

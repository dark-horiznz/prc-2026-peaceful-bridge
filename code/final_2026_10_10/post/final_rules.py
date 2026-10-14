"""Final rule steps on a system prediction for every ranking row, then the submission file in the template order.

usage: python final_rules.py <system_pred.parquet (MVT_ID, pred)> <movements.parquet> <rome_head_test.parquet>
                             <pub_2025.csv> <pub_2026.csv> <template.parquet> <out.parquet> [--no-level] [--report out.json]

Steps (same order and arithmetic as the v28 assembly; every rule is replayed from the movement fields, never from row IDs):
 1 Rome hedge (v14): LIRF departure, no NM AOBT, gap D = takeoff - schedule > 14,400 s, in the 14.4-20k and 50k+ bands:
   expected value of the copy / +24 h / normal classes from 2025 counts per (band, local-date-cross), Dirichlet prior
   (research_leaps_2026_10_04/analysis/lirf_hedge_loo.py, band_pred R2, alpha 1).
 2 Rome tail patch (research_jump_2026_10_05/tail/tail_patch.py): LIRF, no LOBT, 10,000 < D <= 25,000 s.
 3 LIRF arrival rule (research_leaps_2026_10_04/analysis/round3/post_lirf_arrival.py).
 4 Level calibration from EUROCONTROL's published monthly taxi-out times in cells that pass the 2025 reliability test
   (research_leaps_2026_10_04/analysis/round3/level_calib.py + apply_level.py), then the LOBT window, rounding, floor 0.
"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for a in ["pred", "movements", "rome_head", "pub25", "pub26", "template", "out"]:
    ap.add_argument(a)
ap.add_argument("--no-level", action="store_true"); ap.add_argument("--report", default="")
ap.add_argument("--caps", action="store_true", help="step 5: y <= d where d > 2 h (not Rome's hedge cells), LEMD / LEBL <= 3604 s")
args = ap.parse_args()
W = 3606.0; CAP = 7200
A = pd.read_parquet(args.movements, columns=["MVT_ID", "PHASE", "ADEP", "ADES", "FLIGHT", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f",
                                              "AOBT_3_f", "BLOCK_TIME_UTC", "TAXITIME_SEC", "split"])
tpl = pd.read_parquet(args.template); ids = tpl.MVT_ID_mvt.astype("int64")
P = pd.read_parquet(args.pred).set_index("MVT_ID").pred
assert P.index.is_unique and set(ids) <= set(P.index), "prediction missing for template rows"
vals = P.reindex(ids).to_numpy(float)
vals = np.maximum(np.round(vals), 0)
rep = {}
pos = pd.Series(np.arange(len(ids)), index=ids.to_numpy())
loc = lambda s: s.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome")

# ---------------------------------------------------------------- 1 Rome hedge (v14)
d = A[(A.PHASE == "DEP") & (A.ADEP == "LIRF")].copy()
d["D"] = (d.MVT_TIME_UTC - d.SCHED_TIME_UTC).dt.total_seconds(); d["y"] = d.TAXITIME_SEC
est = d.MVT_TIME_UTC - pd.Timedelta(minutes=17)
d["cross"] = (loc(est).dt.normalize().dt.tz_localize(None) - loc(d.SCHED_TIME_UTC).dt.normalize().dt.tz_localize(None)).dt.days.clip(0, 1)
d["cls"] = np.select([(d.y - d.D).abs() <= 10, (d.y > 80000) & (d.y < 92000), d.y <= 7200], ["echo", "p24", "norm"], "other")
cell = d.AOBT_3_f.isna() & (d.D > 14400)
tr = d[(d.split == "train") & cell].reset_index(drop=True); rk = d[(d.split == "rank") & cell].reset_index(drop=True)
NORM = 1200.0; P24 = 86400 + 1150.0; bins = [14400, 20000, 30000, 50000, 1e9]
tr["b"] = pd.cut(tr.D, bins, labels=False); rk["b"] = pd.cut(rk.D, bins, labels=False)
def band_pred(row, alpha=1.0):
    g = tr[(tr.b == row.b) & (tr.cross == row.cross)]; n = len(g)
    cnt = {c: (g.cls == c).sum() for c in ["echo", "p24", "norm"]}; pri = {"echo": 0.7, "p24": 0.1, "norm": 0.2}
    tot = n + alpha * 3
    pe, pp, pn = [(cnt[c] + alpha * pri[c] * 3) / tot for c in ("echo", "p24", "norm")]
    return (pe * row.D + pp * P24 + pn * NORM) / (pe + pp + pn)
rk = rk[rk.b.isin([0, 3]) & rk.MVT_ID.isin(pos.index)]
hv = np.array([band_pred(r) for r in rk.itertuples()])
vals[pos[rk.MVT_ID].to_numpy()] = np.round(hv)
rep["hedge_rows"] = int(len(rk))

# ---------------------------------------------------------------- 2 Rome tail patch
dt = d[d.LOBT_f.isna()].copy()
dt["g"] = dt.D; dt["cp"] = ((dt.BLOCK_TIME_UTC - dt.SCHED_TIME_UTC).dt.total_seconds().abs() <= 6)
def pbx_of(lo, hi):
    t = dt[(dt.split == "train") & (dt.g > lo) & (dt.g <= hi)]
    return {cr: (t[t.cross == cr].cp.sum() + 0.7 * 3) / ((t.cross == cr).sum() + 3) for cr in (0, 1)}
pbx_a, pbx_b = pbx_of(14400, 20000), pbx_of(20000, 25000)
H = pd.read_parquet(args.rome_head)
r = dt[(dt.split == "rank") & (dt.g > 10000) & (dt.g <= 25000) & dt.MVT_ID.isin(pos.index)].merge(H[["MVT_ID", "p_head", "p_logloss", "n_own"]], on="MVT_ID", how="left")
assert r.p_head.notna().all(), "Rome head missing for tail rows"
cur = vals[pos[r.MVT_ID].to_numpy()]
pa = 0.5 * (r.p_head + r.p_logloss).to_numpy()
pb = np.where(r.g <= 20000, r.cross.map(pbx_a), r.cross.map(pbx_b))
p = np.where(r.g <= 14400, pa, 0.5 * pa + 0.5 * pb)
mix = p * r.g.to_numpy() + (1 - p) * r.n_own.to_numpy()
new = np.where(r.g <= 14400, 0.5 * cur + 0.5 * mix, mix)
vals[pos[r.MVT_ID].to_numpy()] = np.maximum(np.round(new), 0)
rep["tail_rows"] = int(len(r)); rep["tail_priors"] = {"14.4-20k": pbx_a, "20-25k": pbx_b}

# ---------------------------------------------------------------- 3 LIRF arrival rule
APT = {"EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"}
dep = A[(A.PHASE == "DEP") & (A.split == "rank")]; arr = A[A.PHASE == "ARR"]
nm = dep[dep.LOBT_f.isna() & (dep.ADEP.astype(str) == "LIRF") & dep.ADES.astype(str).isin(APT)]
cand = arr[["FLIGHT", "ADEP", "ADES", "MVT_TIME_UTC", "LOBT_f", "AOBT_3_f"]].rename(columns={"MVT_TIME_UTC": "T_arr", "LOBT_f": "LOBT_a", "AOBT_3_f": "AOBT_a"})
m = nm.merge(cand, on=["FLIGHT", "ADEP", "ADES"], how="inner")
m["dt"] = (m.T_arr - m.MVT_TIME_UTC).dt.total_seconds()
m = m[(m.dt > 0) & (m.dt < 6 * 3600)].sort_values("dt").drop_duplicates("MVT_ID")
m = m[m.LOBT_a.notna() & m.AOBT_a.notna()].copy()
m["gL"] = (m.MVT_TIME_UTC - m.LOBT_a).dt.total_seconds(); m["gA"] = (m.MVT_TIME_UTC - m.AOBT_a).dt.total_seconds()
m["gS"] = (m.MVT_TIME_UTC - m.SCHED_TIME_UTC).dt.total_seconds()
m = m[((m.gS - m.gL).abs() <= 3606) & (m.gS >= 4400) & m.MVT_ID.isin(pos.index)]
vals[pos[m.MVT_ID].to_numpy()] = np.round(np.maximum(m.gA - 51 + 112.0, 0))
rep["arrival_rule_rows"] = int(len(m))

# ---------------------------------------------------------------- 4 level calibration + LOBT window
def pub(path):
    Q = pd.read_csv(path); Q["pub"] = (Q.TOTAL_REF_TIME_MIN + Q.TOTAL_ADD_TIME_MIN) / Q.TOTAL_REF_NB_FL * 60; Q["rs"] = Q.TOTAL_REF_NB_FL / Q.TF
    Q["MONTH_NUM"] = Q.MONTH_NUM.astype(int)
    return Q.set_index(["MONTH_NUM", "APT_ICAO"])
P25, P26 = pub(args.pub25), pub(args.pub26)
D = A[A.PHASE == "DEP"].copy(); D["m"] = D.MVT_TIME_UTC.dt.month; D["apt"] = D.ADEP.astype(str)
trd = D[D.split == "train"]
act = trd.groupby(["m", "apt"]).TAXITIME_SEC.apply(lambda s: s.clip(0, CAP).mean())
gap = (act - P25.pub.reindex(act.index)).rename("d")
SUMMER = [4, 5, 6, 7, 8, 9, 10]; WINTER = [1, 2, 11, 12]
def src_months(mth):
    if mth == 7: return [4, 5, 6, 8, 9, 10]          # as in v28
    if mth == 1: return [2, 11, 12]                   # as in v28
    return [x for x in (SUMMER if mth in SUMMER else WINTER) if x != mth]
def d_ref(apt, mth):
    g = gap.reindex([(x, apt) for x in src_months(mth)]).dropna(); return g.median(), g.std()
# v28 cells (validated on Jan / Jul 2025) + Feb / Jun cells passing the same test on Feb / Jun 2025: |d_ref - d| <= 6 s
RELIABLE = {("EDDF", 7), ("EDDM", 7), ("EGLL", 1), ("EGLL", 7), ("EHAM", 1), ("EHAM", 7), ("LEBL", 1), ("LEBL", 7), ("LEMD", 7), ("LSZH", 7), ("LTFM", 7)}
DEICE = {"EDDF", "EDDM", "LSZH", "LFPG", "LTFM"}
checks = {}
for apt in sorted(APT):
    for mth in (2, 6):
        if mth == 2 and apt in DEICE:
            continue
        dr, sd = d_ref(apt, mth); dtrue = gap.get((mth, apt), np.nan)
        ok = (not np.isnan(sd)) and sd <= 15.0 and abs(dr - dtrue) <= 6.0
        checks[f"{apt}-{mth}"] = dict(d_ref=round(float(dr), 1), d_2025=round(float(dtrue), 1), sd=round(float(sd), 1), ok=bool(ok))
        if ok:
            RELIABLE.add((apt, mth))
RELIABLE = {(a, mth) for a, mth in RELIABLE if abs(P26.rs.get((mth, a), np.nan) - P25.rs.get((mth, a), np.nan)) <= 0.02}
rep["level_checks_FebJun"] = checks; rep["level_cells"] = sorted(f"{a}-{mth}" for a, mth in RELIABLE)
T = pd.DataFrame({"MVT_ID": ids.to_numpy()}).merge(D[["MVT_ID", "m", "apt", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "AOBT_3_f"]], on="MVT_ID", how="left")
new = vals.copy(); shifts = {}
if not args.no_level:
    for (apt, mth), g in T.groupby(["apt", "m"]):
        if (apt, mth) not in RELIABLE:
            continue
        dr, _ = d_ref(apt, mth)
        implied = P26.pub.get((mth, apt), np.nan) + dr
        bias = np.clip(vals[g.index], 0, CAP).mean() - implied
        new[g.index] = vals[g.index] - bias
        shifts[f"{apt}-{mth}"] = round(float(-bias), 1)
rep["level_shifts"] = shifts
gL = (T.MVT_TIME_UTC - T.LOBT_f).dt.total_seconds().to_numpy()
new = np.where(np.isnan(gL), new, np.clip(new, np.maximum(gL - W, 0), gL + W))
# ---------------------------------------------------------------- 5 caps (--caps): y <= d where d > 2 h (23 of 39,809 such 2025
# departures exceed d + 120 s), except Rome's hedge / tail cells whose +24 h class lies above d; LEMD / LEBL y <= 3604 s
# (2025 maxima 3598 / 3604). 2025 out-of-fold: 96 rows, no month worse (Feb -18.5, Oct -51.3 MSE per row of the month).
# Ideas first described publicly by another participant; verified here.
if args.caps:
    dd = (T.MVT_TIME_UTC - T.SCHED_TIME_UTC).dt.total_seconds().to_numpy()
    rome_cell = (T.apt.to_numpy() == "LIRF") & (T.AOBT_3_f.isna() | T.LOBT_f.isna()).to_numpy() & (dd > 10000)
    k = (dd > 7200) & (new > dd) & ~rome_cell; new = np.where(k, dd, new)
    k2 = np.isin(T.apt.to_numpy(), ["LEMD", "LEBL"]) & (new > 3604); new = np.where(k2, 3604, new)
    rep["caps_rows"] = int(k.sum() + k2.sum())
out = tpl[["MVT_ID_mvt"]].copy(); out["TAXITIME_SEC_mvt"] = np.maximum(np.round(new), 0).astype("int32")   # as every scored upload
assert len(out) == len(tpl) and out.notna().all().all() and (out.TAXITIME_SEC_mvt >= 0).all()
out.to_parquet(args.out, index=False)
rep["rows"] = int(len(out))
print(json.dumps(rep, indent=1, default=str))
if args.report:
    json.dump(rep, open(args.report, "w"), indent=1, default=str)

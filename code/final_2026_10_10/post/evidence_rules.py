"""Two evidence steps after the meta-corrector (step B10).

1. Recovered-orphan window. A departure without an NM match (no LOBT) whose flight lands at one of the ten airports appears
   there as an NM-matched arrival (same flight number, origin and destination, landing 10 min to 20 h after our take-off).
   That arrival carries the flight's LOBT. The organisers joined movements to NM flights only when off-block - LOBT lay within
   +-3606 s, so a failed join means y lies outside take-off - LOBT +- 3606 s (+25 s for the take-off dither of the ranking
   files). A prediction inside that interval moves to the upper edge when the lower edge is below 120 s or the upper edge is
   nearer, else to the lower edge; at Rome (LIRF) a departure moved up takes d = take-off - schedule when d lies above the
   window (2025: all 9 such rows were recorded at the schedule time). Airports: LIRF, LTFM, EGLL, LEMD, EDDM, where every
   2025 recovered orphan's label lies outside its window (109, 81, 81, 94, 113 departures; EHAM 78 %, LEBL 93 %, so not used).
   Idea first described publicly by another participant; verified here.
2. Stand-departure blend. Where the own-aircraft ADS-B track was seen leaving its known stand (ab_taxi_left_st, 0-7200 s
   before take-off), y_e = that time + the airport's 2025 median offset, and the prediction moves by w (y_e - prediction), with
   w the clipped through-origin slope fitted on 2025 per |y_e - prediction| band (60 / 180 / 600 s) and stand-track
   uncertainty (<= 30 s or more). Disagreements above 600 s get no weight. A related blend was described publicly by another participant.

Both steps are fitted and checked on the 2025 month-out prediction of the meta-corrector (META_MO12_OUT); the second step's
offsets and weights for each scored 2025 month come from the other eleven. Caps of final_rules.py and the LOBT window are
re-applied, then rounding.

usage: python evidence_rules.py <meta_out.parquet> <movements.parquet> <adsb_features.parquet> <meta_mo12_2025.parquet>
                                <out.parquet> [--report out.json]
"""
import sys, json, argparse
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for a in ["sub", "mov", "adsb", "mo12", "out"]:
    ap.add_argument(a)
ap.add_argument("--report", default="")
args = ap.parse_args()
APT = ["EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"]
ORPH_APTS = {"LIRF", "LTFM", "EGLL", "LEMD", "EDDM"}
W_JOIN = 3606.0 + 25.0
BANDS = [-1, 60, 180, 600, 1e12]
rep = {}

M = pd.read_parquet(args.mov, columns=["MVT_ID", "PHASE", "FLIGHT", "ADEP", "ADES", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f", "AOBT_3_f"])
for c in ["FLIGHT", "ADEP", "ADES"]:
    M[c] = M[c].astype(str)
dep = M[(M.PHASE == "DEP") & M.LOBT_f.isna() & M.ADEP.isin(ORPH_APTS) & M.ADES.isin(APT)]
arr = M[(M.PHASE == "ARR") & M.LOBT_f.notna()][["FLIGHT", "ADEP", "ADES", "MVT_TIME_UTC", "LOBT_f"]].rename(
    columns={"MVT_TIME_UTC": "T_arr", "LOBT_f": "LOBT_a"})
o = dep.merge(arr, on=["FLIGHT", "ADEP", "ADES"]); o["dt"] = (o.T_arr - o.MVT_TIME_UTC).dt.total_seconds()
o = o[(o.dt >= 600) & (o.dt <= 72000)].sort_values("dt").drop_duplicates("MVT_ID")
o["gL"] = (o.MVT_TIME_UTC - o.LOBT_a).dt.total_seconds(); WIN = o.set_index("MVT_ID").gL
Mi = M[M.PHASE == "DEP"].set_index("MVT_ID")


def orphan_window(ids, pred):
    p = pred.copy(); g = WIN.reindex(ids).to_numpy(); lo, hi = g - W_JOIN, g + W_JOIN
    ins = np.isfinite(g) & (p > lo) & (p < hi)
    up = ins & ((lo < 120) | ((hi - p) <= (p - lo))); dn = ins & ~up
    m = Mi.reindex(ids); d = (m.MVT_TIME_UTC - m.SCHED_TIME_UTC).dt.total_seconds().to_numpy()
    lirf = (m.ADEP.to_numpy() == "LIRF")
    p[up] = np.where(lirf[up] & (d[up] > hi[up]), d[up], hi[up]); p[dn] = lo[dn]
    return p, int(ins.sum())


E = pd.read_parquet(args.adsb, columns=["MVT_ID", "ab_taxi_left_st", "ab_unc_st"]).set_index("MVT_ID")


def evidence(ids):
    e = E.reindex(ids); ev = e.ab_taxi_left_st.to_numpy(); ok = np.isfinite(ev) & (ev > 0) & (ev < 7200)
    return ev, ok, (e.ab_unc_st.to_numpy() <= 30)


def fit_blend(apt, ev, y, pred):
    """per-airport offsets (median y - ev) and weights per (|y_e - pred| band, low uncertainty) from labelled rows."""
    off = pd.Series(y - ev).groupby(apt).agg(["median", "size"]); pooled = float(np.median(y - ev))
    offs = {a: (float(r["median"]) if r["size"] >= 50 else pooled) for a, r in off.iterrows()}
    return offs, pooled


def apply_blend(apt, ev, lu, pred, offs, pooled, weights=None, y=None):
    ye = ev + np.array([offs.get(a, pooled) for a in apt]); b = np.digitize(np.abs(ye - pred), BANDS[1:-1])
    if weights is None:   # fit
        weights = {}
        for k in range(len(BANDS) - 1):
            for u in (False, True):
                s = (b == k) & (lu == u); x = (ye - pred)[s]; r = (y - pred)[s]
                weights[(k, u)] = float(np.clip((x * r).sum() / max((x * x).sum(), 1e-9), 0, 1)) if s.sum() >= 100 else 0.0
        return weights
    w = np.array([weights[(k, bool(u))] for k, u in zip(b, lu)])
    return pred + w * (ye - pred)


# ---------------------------------------------------------------- 2025: fit and month-out check
V = pd.read_parquet(args.mo12); ids25 = V.MVT_ID.to_numpy(); y25 = V.y.to_numpy(); mo = V.mo.to_numpy()
p0 = V.pred.to_numpy(); p1, n1 = orphan_window(ids25, p0)
ev, ok, lu = evidence(ids25); apt25 = Mi.reindex(ids25).ADEP.to_numpy()
p2 = p1.copy()
for m in range(1, 13):
    tr, te = ok & (mo != m), ok & (mo == m)
    offs, pooled = fit_blend(apt25[tr], ev[tr], y25[tr], p1[tr])
    wts = apply_blend(apt25[tr], ev[tr], lu[tr], p1[tr], offs, pooled, None, y25[tr])
    p2[te] = apply_blend(apt25[te], ev[te], lu[te], p1[te], offs, pooled, wts)
r = lambda a, ms: np.sqrt(np.mean((a[np.isin(mo, ms)] - y25[np.isin(mo, ms)]) ** 2))
for name, a, b in [("orphan window", p1, p0), ("stand-departure blend", p2, p1), ("both", p2, p0)]:
    rep[f"2025 month-out {name}"] = {n: round(r(a, ms) - r(b, ms), 3) for n, ms in [("Jan+Jul", [1, 7]), ("Feb+Jun", [2, 6]), ("all", list(range(1, 13)))]}
    rep[f"2025 month-out {name}"]["months better"] = int(sum(r(a, [m]) < r(b, [m]) for m in range(1, 13)))
rep["2025 orphan rows moved"] = n1
offs, pooled = fit_blend(apt25[ok], ev[ok], y25[ok], p1[ok]); wts = apply_blend(apt25[ok], ev[ok], lu[ok], p1[ok], offs, pooled, None, y25[ok])
rep["offsets"] = {a: round(v, 1) for a, v in offs.items()}; rep["weights"] = {f"band{k}_{'lowunc' if u else 'other'}": round(w, 3) for (k, u), w in wts.items()}

# ---------------------------------------------------------------- ranking rows
S = pd.read_parquet(args.sub); ids = S.MVT_ID_mvt.astype("int64").to_numpy(); cur = S.TAXITIME_SEC_mvt.to_numpy(float)
q1, n_o = orphan_window(ids, cur)
ev, ok, lu = evidence(ids); apt = Mi.reindex(ids).ADEP.to_numpy(); q2 = q1.copy()
q2[ok] = apply_blend(apt[ok], ev[ok], lu[ok], q1[ok], offs, pooled, wts)
m = Mi.reindex(ids); d = (m.MVT_TIME_UTC - m.SCHED_TIME_UTC).dt.total_seconds().to_numpy()
rome_cell = (apt == "LIRF") & (m.AOBT_3_f.isna() | m.LOBT_f.isna()).to_numpy() & (d > 10000)
q2 = np.where((d > 7200) & (q2 > d) & ~rome_cell, d, q2)
q2 = np.where(np.isin(apt, ["LEMD", "LEBL"]) & (q2 > 3604), 3604, q2)
gL = (m.MVT_TIME_UTC - m.LOBT_f).dt.total_seconds().to_numpy(); fin = np.isfinite(gL)
q2[fin] = np.clip(q2[fin], np.maximum(gL[fin] - 3606, 0), gL[fin] + 3606)
out = S[["MVT_ID_mvt"]].copy(); out["TAXITIME_SEC_mvt"] = np.maximum(np.round(q2), 0).astype("int32")
assert len(out) == len(S) and out.notna().all().all()
out.to_parquet(args.out, index=False)
dd = out.TAXITIME_SEC_mvt.to_numpy(float) - cur
rep.update(orphan_rows_moved=n_o, blend_rows=int(ok.sum()), rows_changed=int((dd != 0).sum()), rms_change=round(float(np.sqrt(np.mean(dd ** 2))), 2),
           max_change=round(float(np.abs(dd).max()), 1))
print(json.dumps(rep, indent=1))
if args.report:
    json.dump(rep, open(args.report, "w"), indent=1)

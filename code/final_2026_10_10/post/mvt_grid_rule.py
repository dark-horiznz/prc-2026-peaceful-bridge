"""Take-off-time precision rule at LFPG (step B11).

The organisers' movement times come from airport reports in whole minutes plus a random shift of at most 6 s (the shift is drawn
again for every file release). At LFPG, EGLL, LTFM, LIRF and EDDM the second of a take-off time therefore takes only the 13 values
54..59 and 0..6. 97 LFPG departures of 2025 break this: their second is 7..53. Their take-off time comes from another source, the
airport off-block stayed near the flight-plan time LOBT, and the label is about MVT - LOBT minus a small offset (median over the 97
rows: 242 s) with quantiles 1.4 / 4.5 / 10.1 ks, while the trees read a normal taxi there (NM's AOBT_3 follows the take-off).
Rule: for a flagged LFPG departure with an NM record, raise the prediction to MVT - LOBT - offset (never lower it), then project onto
the NM join window |label - (MVT - LOBT)| <= 3606 s and floor at 0.

A row that is off the grid in one release can look on-grid in another (the shift is at most 6 s), so a row counts as flagged when
any supplied release shows it off the grid (same MVT_ID). Rows without LOBT are left alone.

Idea first described publicly by another participant (rule P1).
Verified here on our own 2025 month-out predictions: the rule improves all 12 months (Jan+Jul -0.35, Feb+Jun -0.17, all -0.24 RMSE).
Offset: median of MVT - LOBT - label over the 2025 flagged rows (2025 only, no 2026 label is used).

usage: python mvt_grid_rule.py <in.parquet> <ranking.parquet> <movements.parquet> <out.parquet> [--also other_ranking.parquet ...] [--report out.json]
   in/out: submission template format (MVT_ID_mvt, TAXITIME_SEC_mvt); ranking: the release the predictions belong to (its MVT_TIME and
   LOBT are used); movements: the training movement table (2025 labels) from features/movements.py.
"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for a in ["sub", "ranking", "mov", "out"]:
    ap.add_argument(a)
ap.add_argument("--also", nargs="*", default=[]); ap.add_argument("--report", default="")
args = ap.parse_args()
W = 3606.0
APTS = {"LFPG"}
COLS = ["MVT_ID_mvt", "PHASE_mvt", "ADEP_mvt", "MVT_TIME_UTC_mvt", "LOBT_flt"]


def off_grid(t):
    s = t.dt.second
    return (s > 6) & (s < 54)


def flagged_ids(path):
    d = pd.read_parquet(path, columns=COLS)
    d = d[(d.PHASE_mvt == "DEP") & d.ADEP_mvt.astype(str).isin(APTS)]
    return set(d.MVT_ID_mvt[off_grid(d.MVT_TIME_UTC_mvt)].astype("int64"))


# offset from the 2025 labelled departures
M = pd.read_parquet(args.mov, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "LOBT_f", "TAXITIME_SEC", "split"])
M = M[(M.PHASE == "DEP") & (M.split == "train") & M.ADEP.astype(str).isin(APTS) & M.LOBT_f.notna()]
M = M[off_grid(M.MVT_TIME_UTC)]
offset = float(np.median((M.MVT_TIME_UTC - M.LOBT_f).dt.total_seconds() - M.TAXITIME_SEC))

R = pd.read_parquet(args.ranking, columns=COLS)
R = R[(R.PHASE_mvt == "DEP")].set_index("MVT_ID_mvt")
flag = set(flagged_ids(args.ranking))
for p in args.also:
    flag |= flagged_ids(p)

S = pd.read_parquet(args.sub)
ids = S.MVT_ID_mvt.astype("int64").to_numpy(); pred = S.TAXITIME_SEC_mvt.to_numpy(float)
r = R.reindex(ids)
ml = (r.MVT_TIME_UTC_mvt - r.LOBT_flt).dt.total_seconds().to_numpy()
hit = np.isin(ids, np.fromiter(flag, dtype="int64")) & np.isfinite(ml)
new = pred.copy()
tgt = ml - offset
new[hit] = np.clip(np.maximum(pred[hit], tgt[hit]), np.maximum(ml[hit] - W, 0), ml[hit] + W)
out = S[["MVT_ID_mvt"]].copy(); out["TAXITIME_SEC_mvt"] = np.maximum(np.round(new), 0).astype("int32")
assert len(out) == len(S) and (out.MVT_ID_mvt.to_numpy() == S.MVT_ID_mvt.to_numpy()).all()
out.to_parquet(args.out, index=False)
d = out.TAXITIME_SEC_mvt.to_numpy(float) - pred
rep = dict(offset_s=round(offset, 1), offset_rows_2025=int(len(M)), flagged_in_file=int(hit.sum()), rows_raised=int((d > 0.5).sum()),
           rows_changed=int((np.abs(d) > 0.5).sum()), mean_raise_s=round(float(d[d > 0.5].mean()), 1) if (d > 0.5).any() else 0.0,
           max_raise_s=round(float(d.max()), 1), rms_change_s=round(float(np.sqrt(np.mean(d ** 2))), 3))
print(json.dumps(rep, indent=1))
if args.report:
    json.dump(rep, open(args.report, "w"), indent=1)

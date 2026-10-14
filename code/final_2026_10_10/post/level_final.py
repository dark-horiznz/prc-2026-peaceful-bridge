"""Level re-assertion after the whole chain (step B12): airport-months whose published EUROCONTROL mean is an exact reference.

EUROCONTROL publishes the mean taxi-out time per airport and month (taxi-out additional time file: (reference + additional time) per
reference flight). For some airport-months that mean equals the mean of the challenge labels (clipped at 7200 s) almost exactly: in
2025 the difference d = mean(min(label, 7200)) - published has a spread of at most 1.5 s over the other months of the same season
(Heathrow, EGLL: |d| <= 2.4 s in every month of 2025). For such a cell the published value of a 2026 month fixes the month's mean label
to about 2 s. Step 4 of final_rules.py already moves the cells that pass its (looser) test to the published level, but the later layers
(daily reconciliation, meta-corrector, ADS-B stand blend) move the cell mean again. After the whole chain the cell means are within 3.3 s
of the published level everywhere except EGLL (+5.7 / +3.9 / +15.7 / +20.1 s in January / February / June / July 2026), where the stand
blend's 2025 offsets (fitted on months with 4-40 % EGLL coverage) meet 62-98 % coverage in 2026.

Rule: a cell qualifies when the spread of d over its source months is <= 1.5 s, |d_ref - d(same month 2025)| <= 3 s and the share of flights with a reference time moved by at most 0.02 against the same month of 2025 (the filter of final_rules.py). For a qualifying
cell with |bias| >= 3.5 s, bias = mean(min(pred, 7200)) - (published 2026 + d_ref), every prediction of the cell moves by -bias (floor 0),
then the NM LOBT window is re-applied. d_ref and the source months are those of final_rules.py. Only 2025 labels and published
aggregates are used.

2025 check (EGLL, predictions out of fold, all 12 months corrected with the same formula): total squared error falls (dMSE -0.38 over all
airports; the 2025 biases are only +-1..6 s, so this is the noise floor of the method; the 2026 biases are 16-20 s in June / July).
The same signal appears independently in the daily equation (K - sum of predicted delays per flight: EGLL July 2026 +17.0 s against +6..10 s in 2025
months) and in the ADS-B stand evidence (median prediction - evidence estimate: +23 s in 2026 against +5..14 s in 2025).

usage: python level_final.py <in.parquet> <ranking.parquet> <movements.parquet> <pub_2025.csv> <pub_2026.csv> <out.parquet> [--report out.json]
"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
for a in ["sub", "ranking", "mov", "pub25", "pub26", "out"]:
    ap.add_argument(a)
ap.add_argument("--report", default=""); ap.add_argument("--min-shift", type=float, default=3.5)
ap.add_argument("--max-sd", type=float, default=1.5); ap.add_argument("--max-dref-dev", type=float, default=3.0)
args = ap.parse_args()
CAP, W = 7200, 3606.0
SUMMER = [4, 5, 6, 7, 8, 9, 10]; WINTER = [1, 2, 11, 12]


def pub(path):
    Q = pd.read_csv(path); Q["pub"] = (Q.TOTAL_REF_TIME_MIN + Q.TOTAL_ADD_TIME_MIN) / Q.TOTAL_REF_NB_FL * 60
    Q["MONTH_NUM"] = Q.MONTH_NUM.astype(int); Q["rs"] = Q.TOTAL_REF_NB_FL / Q.TF
    return Q.set_index(["MONTH_NUM", "APT_ICAO"])


def src_months(mth):          # as in final_rules.py
    if mth == 7: return [4, 5, 6, 8, 9, 10]
    if mth == 1: return [2, 11, 12]
    return [x for x in (SUMMER if mth in SUMMER else WINTER) if x != mth]


P25, P26 = pub(args.pub25), pub(args.pub26)
M = pd.read_parquet(args.mov, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "TAXITIME_SEC", "split"])
tr = M[(M.PHASE == "DEP") & (M.split == "train")].copy(); tr["m"] = tr.MVT_TIME_UTC.dt.month; tr["apt"] = tr.ADEP.astype(str)
act = tr.groupby(["m", "apt"]).TAXITIME_SEC.apply(lambda s: s.clip(0, CAP).mean())
gap = (act - P25.pub.reindex(act.index)).rename("d")

R = pd.read_parquet(args.ranking, columns=["MVT_ID_mvt", "PHASE_mvt", "ADEP_mvt", "MVT_TIME_UTC_mvt", "LOBT_flt"])
R = R[R.PHASE_mvt == "DEP"].set_index("MVT_ID_mvt")
S = pd.read_parquet(args.sub); ids = S.MVT_ID_mvt.astype("int64").to_numpy(); pred = S.TAXITIME_SEC_mvt.to_numpy(float)
r = R.reindex(ids); apt = r.ADEP_mvt.astype(str).to_numpy(); mon = r.MVT_TIME_UTC_mvt.dt.month.to_numpy()
gL = (r.MVT_TIME_UTC_mvt - r.LOBT_flt).dt.total_seconds().to_numpy()
new = pred.copy(); rep = {"cells": {}}
for a in sorted(set(apt)):
    for m in sorted(set(mon[apt == a])):
        g = gap.reindex([(x, a) for x in src_months(m)]).dropna()
        if len(g) < 3:
            continue
        dref, sd = float(g.median()), float(g.std()); d_same = gap.get((m, a), np.nan)
        pub_m = P26.pub.get((m, a), np.nan)
        rs_dev = abs(P26.rs.get((m, a), np.nan) - P25.rs.get((m, a), np.nan))     # same filter as final_rules.py: share of flights with a reference time
        if not (np.isfinite(pub_m) and np.isfinite(d_same) and sd <= args.max_sd and abs(dref - d_same) <= args.max_dref_dev and rs_dev <= 0.02):
            continue
        k = (apt == a) & (mon == m)
        bias = float(np.clip(pred[k], 0, CAP).mean() - (pub_m + dref))
        rep["cells"][f"{a}-{m}"] = dict(n=int(k.sum()), bias_s=round(bias, 1), sd_gap=round(sd, 2), d_ref=round(dref, 1), applied=bool(abs(bias) >= args.min_shift))
        if abs(bias) >= args.min_shift:
            new[k] = np.maximum(pred[k] - bias, 0)
fin = np.isfinite(gL)
new[fin] = np.clip(new[fin], np.maximum(gL[fin] - W, 0), gL[fin] + W)
out = S[["MVT_ID_mvt"]].copy(); out["TAXITIME_SEC_mvt"] = np.maximum(np.round(new), 0).astype("int32")
assert len(out) == len(S) and (out.MVT_ID_mvt.to_numpy() == S.MVT_ID_mvt.to_numpy()).all()
out.to_parquet(args.out, index=False)
d = out.TAXITIME_SEC_mvt.to_numpy(float) - pred
rep.update(rows_changed=int((np.abs(d) > 0.5).sum()), rms_change_s=round(float(np.sqrt(np.mean(d ** 2))), 3))
print(json.dumps(rep, indent=1))
if args.report:
    json.dump(rep, open(args.report, "w"), indent=1)

"""Airport-month level calibration from EUROCONTROL's published monthly taxi-out times (open data,
https://www.eurocontrol.int/performance/data/download/csv/taxi_out_additional_time_YYYY.csv).

published mean = (TOTAL_REF_TIME_MIN + TOTAL_ADD_TIME_MIN) / TOTAL_REF_NB_FL  (flights with an unimpeded reference only).
In 2025 the gap  d = mean(min(label, 7200)) - published  is stable month to month at most airports outside the de-icing season.
Estimator for airport A, month m:  implied = published(A, m) + d_ref(A, m);  bias = mean(min(pred, 7200)) - implied;
new pred = pred - s * bias  (only cells whose d_ref is reliable).
usage: python level_calib.py <validation preds parquet (MVT_ID, apt, y, final)> <pub_2025.csv> <pub_2026.csv> [<test file to shift> <out>]
Validation: Jan/Jul 2025 treated as unknown; d_ref from the other 2025 months (summer months for July; Feb/Nov/Dec for January).
"""
import sys
import numpy as np, pandas as pd
val_path, p25, p26 = sys.argv[1:4]
CACHE = "<scratch>"
CAP = 7200
SUMMER = [4, 5, 6, 8, 9, 10]; WINTER = [2, 11, 12]
DEICE = {"EDDF", "EDDM", "LSZH", "LFPG", "LTFM"}   # winter gap unstable (reference coverage collapses with de-icing)


def pub(path):
    P = pd.read_csv(path); P["pub"] = (P.TOTAL_REF_TIME_MIN + P.TOTAL_ADD_TIME_MIN) / P.TOTAL_REF_NB_FL * 60
    return P.set_index(["MONTH_NUM", "APT_ICAO"]).pub


P25, P26 = pub(p25), pub(p26)
A = pd.read_parquet(CACHE, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "TAXITIME_SEC", "split"])
A = A[A.PHASE == "DEP"]; A["m"] = A.MVT_TIME_UTC.dt.month; A["apt"] = A.ADEP.astype(str)
tr = A[A.split == "train"]
act = tr.groupby(["m", "apt"]).TAXITIME_SEC.apply(lambda s: s.clip(0, CAP).mean())
d = (act - P25.reindex(act.index)).rename("d").reset_index()
APTS = sorted(A.apt.unique()) if False else ["EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"]


def d_ref(apt, m, months_avail):
    g = d[(d.apt == apt) & d.m.isin(months_avail)]
    return g.d.median(), g.d.std()


def calib(frame, pred_col, P, months_src, s, reliable_sd=15.0, use_same_month=False):
    out = frame[pred_col].to_numpy().copy(); rep = []
    for (apt, m), g in frame.groupby(["apt", "m"]):
        if apt not in APTS:
            continue
        if use_same_month:
            src = [m]
        else:
            src = [x for x in (SUMMER if m == 7 else WINTER) if x != m]
        if m == 1 and apt in DEICE:
            continue
        dr, sd = d_ref(apt, m, src)
        if not use_same_month and (np.isnan(sd) or sd > reliable_sd):
            continue
        implied = P.get((m, apt), np.nan) + dr
        bias = np.clip(g[pred_col], 0, CAP).mean() - implied
        out[g.index.to_numpy()] -= s * bias
        rep.append((apt, m, round(bias, 1), round(dr, 1)))
    return np.maximum(out, 0), rep


if __name__ == "__main__":
    V = pd.read_parquet(val_path).reset_index(drop=True)
    V = V.merge(A[["MVT_ID", "m"]], on="MVT_ID", how="left")
    y = V.y.to_numpy(); f = V.final.to_numpy(); e0 = ((f - y) ** 2)
    for s in [0.5, 0.75, 1.0]:
        new, rep = calib(V, "final", P25, None, s)
        e = (new - y) ** 2
        print(f"validation s={s}: RMSE {np.sqrt(e0.mean()):.3f} -> {np.sqrt(e.mean()):.3f}  (SSE {(e.sum() - e0.sum()) / 1e9:+.4f} bn)")
    print("cells (apt, month, est. bias of our prediction, d_ref):", rep)
    if len(sys.argv) > 5:
        T = pd.read_parquet(sys.argv[4]); T["MVT_ID"] = T.MVT_ID_mvt.astype("int64")
        T = T.merge(A[["MVT_ID", "m", "apt"]], on="MVT_ID", how="left"); T["pred"] = T.TAXITIME_SEC_mvt.astype(float)
        for s in [1.0]:
            new, rep = calib(T, "pred", P26, None, s, use_same_month=False)
        print("2026 cells (apt, month, est. bias, d_ref):", rep)

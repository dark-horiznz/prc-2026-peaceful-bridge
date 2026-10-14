"""Shift a submission by the airport-month level bias implied by EUROCONTROL's published monthly taxi-out times,
only in cells where the estimator was accurate on 2025 (|estimated - true bias| <= 6 s on Jan/Jul 2025 validation),
then re-apply the LOBT window.
usage: python apply_level.py <in.parquet> <pub_2025.csv> <pub_2026.csv> <out.parquet> [shrink=1.0]"""
import sys, os
import numpy as np, pandas as pd
sys.argv_saved = list(sys.argv)
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "level_calib.py")).read().split('if __name__ == "__main__":')[0]
inp, p25, p26, out_path = sys.argv[1:5]
s = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
sys.argv = ["x", "unused", p25, p26]
exec(src)
RELIABLE = {("EDDF", 7), ("EDDM", 7), ("EGLL", 1), ("EGLL", 7), ("EHAM", 1), ("EHAM", 7), ("LEBL", 1), ("LEBL", 7),
            ("LEMD", 7), ("LSZH", 7), ("LTFM", 7)}
# the published mean covers flights with a reference only: also require that share to be within 2 points of the same month in 2025
def _ref_share(path):
    P = pd.read_csv(path); P["rs"] = P.TOTAL_REF_NB_FL / P.TF
    return P.set_index(["MONTH_NUM", "APT_ICAO"]).rs
RS25, RS26 = _ref_share(p25), _ref_share(p26)
RELIABLE = {(a, m) for a, m in RELIABLE if abs(RS26.get((m, a), np.nan) - RS25.get((m, a), np.nan)) <= 0.02}
print("cells calibrated:", sorted(RELIABLE))
W = 3606.0
S = pd.read_parquet(inp); S["MVT_ID"] = S.MVT_ID_mvt.astype("int64")
X = pd.read_parquet(CACHE, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "LOBT_f"])
X = X[X.PHASE == "DEP"]
T = S.merge(X, on="MVT_ID", how="left"); assert len(T) == len(S)
T["apt"] = T.ADEP.astype(str); T["m"] = T.MVT_TIME_UTC.dt.month
pred = T.TAXITIME_SEC_mvt.to_numpy().astype(float); new = pred.copy(); gain = 0.0
for (apt, m), g in T.groupby(["apt", "m"]):
    if (apt, m) not in RELIABLE:
        continue
    srcm = [x for x in (SUMMER if m == 7 else WINTER) if x != m]
    dr, sd = d_ref(apt, m, srcm)
    implied = P26.get((m, apt), np.nan) + dr
    bias = np.clip(pred[g.index], 0, CAP).mean() - implied
    new[g.index] = pred[g.index] - s * bias
    gain += len(g) * bias ** 2
    print(f"{apt} {m:2d}: rows {len(g):6d} | published {P26.get((m, apt)):.1f} + d_ref {dr:+.1f} = {implied:.1f} | our mean {np.clip(pred[g.index], 0, CAP).mean():.1f} | shift {-s * bias:+.1f} s")
gL = (T.MVT_TIME_UTC - T.LOBT_f).dt.total_seconds().to_numpy()
new = np.where(np.isnan(gL), new, np.clip(new, np.maximum(gL - W, 0), gL + W))
new = np.maximum(np.round(new), 0).astype("int32")
out = S[["MVT_ID_mvt", "TAXITIME_SEC_mvt"]].copy(); out["TAXITIME_SEC_mvt"] = new
assert len(out) == 344841 and out.notna().all().all()
out.to_parquet(out_path, index=False)
N = len(S); mse0 = 251.2023 ** 2
print(f"if the estimated biases are exact: MSE -{gain / N:.0f}  (e.g. 251.20 -> {np.sqrt(mse0 - gain / N):.2f}); rows shifted {(new != pred).sum():,}")

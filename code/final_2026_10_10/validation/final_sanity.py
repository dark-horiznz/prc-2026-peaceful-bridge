"""Label-free sanity report for a final submission (no leaderboard exists for February / June 2026).

usage: python final_sanity.py <submission.parquet> <movements.parquet> <pub_2025.csv> <pub_2026.csv> [<reference submission.parquet>]
Per airport x month of the ranking file:
  * mean(min(pred, 7200)) vs the level implied by EUROCONTROL's published monthly taxi-out time (published + 2025 offset
    d = mean(min(label, 7200)) - published of the same calendar month in 2025): the implied bias of our predictions;
  * our median / 90th percentile vs the same month of 2025 (labels), as a distribution check;
  * against an optional reference file (e.g. the public v28 file for Jan / Jul): RMS difference and mean shift.
"""
import sys
import numpy as np, pandas as pd

sub, mov, p25, p26 = sys.argv[1:5]; ref = sys.argv[5] if len(sys.argv) > 5 else None
CAP = 7200
S = pd.read_parquet(sub); S["MVT_ID"] = S.MVT_ID_mvt.astype("int64")
M = pd.read_parquet(mov, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "TAXITIME_SEC", "split"])
D = M[M.PHASE == "DEP"].copy(); D["apt"] = D.ADEP.astype(str); D["m"] = D.MVT_TIME_UTC.dt.month
def pub(path):
    Q = pd.read_csv(path); Q["pub"] = (Q.TOTAL_REF_TIME_MIN + Q.TOTAL_ADD_TIME_MIN) / Q.TOTAL_REF_NB_FL * 60
    Q["MONTH_NUM"] = Q.MONTH_NUM.astype(int); return Q.set_index(["MONTH_NUM", "APT_ICAO"]).pub
P25, P26 = pub(p25), pub(p26)
tr = D[D.split == "train"]
lab = tr.groupby(["apt", "m"]).TAXITIME_SEC.agg(lab_mean=lambda s: s.clip(0, CAP).mean(), lab_p50="median", lab_p90=lambda s: s.quantile(.9))
T = S.merge(D[["MVT_ID", "apt", "m"]], on="MVT_ID", how="left")
T["pc"] = T.TAXITIME_SEC_mvt.clip(0, CAP)
g = T.groupby(["apt", "m"]).agg(n=("MVT_ID", "size"), pred_mean=("pc", "mean"), pred_p50=("TAXITIME_SEC_mvt", "median"),
                                 pred_p90=("TAXITIME_SEC_mvt", lambda s: s.quantile(.9)))
g = g.join(lab)
g["d2025"] = [lab.lab_mean.get((a, m), np.nan) - P25.get((m, a), np.nan) for a, m in g.index]
g["implied"] = [P26.get((m, a), np.nan) for a, m in g.index] + g.d2025
g["bias_vs_published"] = g.pred_mean - g.implied
g["mean_vs_2025"] = g.pred_mean - g.lab_mean
if ref:
    R = pd.read_parquet(ref).set_index("MVT_ID_mvt").TAXITIME_SEC_mvt
    T["ref"] = T.MVT_ID_mvt.map(R)
    h = T.dropna(subset=["ref"]).assign(d=lambda x: x.TAXITIME_SEC_mvt - x.ref).groupby(["apt", "m"]).d
    g["rms_vs_ref"] = h.apply(lambda s: np.sqrt((s ** 2).mean())); g["shift_vs_ref"] = h.mean()
pd.set_option("display.width", 220)
print(g.round(1).to_string())
print("\nby month: mean |bias vs published| (airport-weighted):", g.assign(ab=g.bias_vs_published.abs()).groupby(level=1).ab.mean().round(1).to_dict())

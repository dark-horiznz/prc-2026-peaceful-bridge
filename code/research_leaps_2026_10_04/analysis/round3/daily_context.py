"""Do EUROCONTROL daily airport indicators predict our airport-day residual?  (v18 recipe validation OOF, Jan+Jul 2025)
Indicators (open data, ansperformance.eu): pre-departure delay per departure (all causes; ATC), arrival ATFM delay per
arrival by cause (D de-icing, W weather, G aerodrome capacity, C/S ATC capacity/staffing, I/N industrial action),
slot adherence (share of regulated departures out of window).  Leave-one-day-out shrunk linear fit per airport group."""
import sys, glob
import numpy as np, pandas as pd
val_path, ec = sys.argv[1], sys.argv[2]
APT = ["EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"]


def rd(name, years=(2025, 2026), bz=False):
    fr = [pd.read_csv(f"{ec}/{name}_{y}.csv" + (".bz2" if bz else ""), encoding="latin-1") for y in years]
    D = pd.concat(fr, ignore_index=True); D = D[D.APT_ICAO.isin(APT)].copy()
    D["date"] = pd.to_datetime(D.FLT_DATE.astype(str).str[:10]).dt.date
    return D


pre = rd("all_pre_departure_delays"); pre["pre_all"] = pre.DLY_ALL_PRE_2 / pre.FLT_DEP_IFR_2
atc = rd("atc_pre_departure_delays"); atc["pre_atc"] = atc.DLY_ATC_PRE_2 / atc.FLT_DEP_IFR_2
dly = rd("apt_dly", bz=True)
for k in ["D", "W", "G", "C", "S", "I", "N"]:
    dly["arr_" + k] = dly[f"DLY_APT_ARR_{k}_1"] / dly.FLT_ARR_1
dly["arr_all"] = dly.DLY_APT_ARR_1 / dly.FLT_ARR_1
slot = rd("atfm_slot_adherence"); slot["slot_out"] = (slot.FLT_DEP_OUT_EARLY_1 + slot.FLT_DEP_OUT_LATE_1) / slot.FLT_DEP_REG_1.replace(0, np.nan)
slot["reg_share"] = slot.FLT_DEP_REG_1 / slot.FLT_DEP_1
K = ["APT_ICAO", "date"]
F = pre[K + ["pre_all"]].merge(atc[K + ["pre_atc"]], on=K, how="outer").merge(
    dly[K + [c for c in dly.columns if c.startswith("arr_")]], on=K, how="outer").merge(slot[K + ["slot_out", "reg_share"]], on=K, how="outer")
F = F.groupby(K).mean().reset_index()   # apt_dly can hold several versions per day
V = pd.read_parquet(val_path)
V["date"] = pd.to_datetime(V.day.astype(str)).dt.date
V["r"] = V.y - V.final
V = V[V.y <= 7200]
R = V.groupby(["apt", "date"]).agg(n=("r", "size"), rmean=("r", "mean")).reset_index().rename(columns={"apt": "APT_ICAO"})
R = R.merge(F, on=K, how="left").fillna(0.0)
X = [c for c in F.columns if c not in K]
print("airport-days:", len(R), "| sd of day-mean residual by airport:", R.groupby("APT_ICAO").rmean.std().round(1).to_dict())
print("correlation of day-mean residual with indicators (pooled):")
print(R[X + ["rmean"]].corr().rmean.drop("rmean").round(2).to_dict())
for a, g in R.groupby("APT_ICAO"):
    cc = g[X + ["rmean"]].corr().rmean.drop("rmean").dropna()
    top = cc.abs().sort_values(ascending=False).head(3)
    print(f"  {a}: " + ", ".join(f"{k} {cc[k]:+.2f}" for k in top.index))
# leave-one-day-out ridge on all airports pooled (+ airport-specific intercept not used: level handled elsewhere)
from sklearn.linear_model import Ridge
Z = R[X].to_numpy(); yv = R.rmean.to_numpy(); w = R.n.to_numpy()
pred = np.zeros(len(R))
for d in R.date.unique():
    tr = (R.date != d).to_numpy()
    m = Ridge(alpha=10.0).fit((Z[tr] - Z[tr].mean(0)) / (Z[tr].std(0) + 1e-9), yv[tr], sample_weight=w[tr])
    pred[~tr] = m.predict((Z[~tr] - Z[tr].mean(0)) / (Z[tr].std(0) + 1e-9))
gain = (w * (yv ** 2 - (yv - pred) ** 2)).sum()
print(f"LODO day-level gain on ordinary rows: SSE {-gain / 1e9:+.4f} bn  (~{-gain / len(V):+.1f} MSE on label<=2h rows)")

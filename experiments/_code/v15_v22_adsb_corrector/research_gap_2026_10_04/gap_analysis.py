"""Gap analysis for the PRC taxi-out challenge (4 Oct 2026).

Produces the gap-analysis tables:
  1. where the validation error of the final system sits (airport x NM state x ADS-B)
  2. the same decomposition re-weighted to the test set (ordinary labels <= 7200 s)
  3. LIRF no-NM delayed rows: copy / shift / normal classes by schedule gap
  4. expected squared error of the LIRF tail rows in the ranking set

usage: python gap_analysis.py <raw_dir> <val_oof.parquet> <features_425.parquet> <submission.parquet>
  raw_dir        folder with training_2025-*.parquet and ranking.parquet (official files)
  val_oof        base_round3_val.parquet (final-system out-of-fold validation, Jan+Jul 2025)
  features_425   ADS-B match table (MVT_ID, split, t_first, t_left_st, taxi_left ...)
  submission     the submitted parquet to analyse on the ranking set (e.g. peaceful-bridge_v19.parquet)
"""
import glob, json, re, sys
import numpy as np, pandas as pd

RAW, VAL, ADSB, SUB = sys.argv[1:5]
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
COLS = ["MVT_ID_mvt", "FLIGHT_mvt", "ADEP_mvt", "ADES_mvt", "PHASE_mvt", "MVT_TIME_UTC_mvt", "BLOCK_TIME_UTC_mvt",
        "SCHED_TIME_UTC_mvt", "TAXITIME_SEC_mvt", "AOBT_3_flt"]

tr = pd.concat([pd.read_parquet(f, columns=COLS) for f in sorted(glob.glob(f"{RAW}/training_2025-*.parquet"))], ignore_index=True)
dep = tr[tr.PHASE_mvt == "DEP"].reset_index(drop=True)
dep["g"] = (dep.MVT_TIME_UTC_mvt - dep.SCHED_TIME_UTC_mvt).dt.total_seconds()
dep["y"] = dep.TAXITIME_SEC_mvt

# ---------------------------------------------------------------- 1. validation decomposition
v = pd.read_parquet(VAL)
m = v.merge(dep.drop(columns=["y"]), left_on="MVT_ID", right_on="MVT_ID_mvt", how="left")
ad = pd.read_parquet(ADSB, columns=["MVT_ID", "split", "t_left_st", "taxi_left", "t_first"])
m = m.merge(ad[["MVT_ID", "t_left_st", "taxi_left", "t_first"]], on="MVT_ID", how="left")
m["adsb"] = m.t_first.notna() | m.t_left_st.notna() | m.taxi_left.notna()
m["ta"] = (m.MVT_TIME_UTC_mvt - m.AOBT_3_flt).dt.total_seconds()
MODE = {"EDDM": 718, "LTFM": 1198}                                       # NM default-taxi plateaus (AOBT_3 = takeoff - 12 / 20 min)
m["plateau"] = [pd.notna(t) and a in MODE and abs(t - MODE[a]) <= 8 for t, a in zip(m.ta, m.apt)]
m["state"] = np.where(m.AOBT_3_flt.isna(), "NM missing", np.where(m.plateau, "NM plateau", "NM informative"))
m["ev"] = np.where(m.adsb, "ADSB", "noADSB")
m["se"] = (m.final - m.y) ** 2
tot, N = m.se.sum(), len(m)
print(f"== 1. validation: RMSE {np.sqrt(tot / N):.2f}, {N} rows")
g = m.groupby(["state", "ev"]).agg(rows=("se", "size"), sse_share=("se", lambda s: s.sum() / tot * 100), rmse=("se", lambda s: np.sqrt(s.mean())))
print(g.round(1))
print(m.groupby("apt").agg(rows=("se", "size"), sse_share=("se", lambda s: s.sum() / tot * 100), rmse=("se", lambda s: np.sqrt(s.mean()))).sort_values("sse_share", ascending=False).round(1))

# ---------------------------------------------------------------- 2. test-weighted ordinary MSE
rk = pd.read_parquet(f"{RAW}/ranking.parquet", columns=COLS)
rk = rk[rk.PHASE_mvt == "DEP"].reset_index(drop=True)
rk = rk.merge(ad[ad.split == "rank"][["MVT_ID", "t_left_st", "taxi_left", "t_first"]], left_on="MVT_ID_mvt", right_on="MVT_ID", how="left")
rk["adsb"] = rk.t_first.notna() | rk.t_left_st.notna() | rk.taxi_left.notna()
rk["apt"] = rk.ADEP_mvt
rk["g"] = (rk.MVT_TIME_UTC_mvt - rk.SCHED_TIME_UTC_mvt).dt.total_seconds()
nt = len(rk)
vv = m[m.y <= 7200].groupby(["apt", "ev"]).se.mean().rename("mse_val")
tc = rk.groupby(["apt", np.where(rk.adsb, "ADSB", "noADSB")]).size().rename("n_test"); tc.index.names = ["apt", "ev"]
t = pd.concat([tc, vv], axis=1).fillna(0)
t["contrib"] = t.n_test * t.mse_val / nt
print("\n== 2. test-weighted ordinary (label <= 2 h) MSE contribution; public MSE of v19 is 244.5739^2 = 59,815")
print(t.round(1))
print("covered non-LIRF %.0f | uncovered non-LIRF %.0f | LIRF %.0f | total ordinary %.0f" % (
    t.xs("ADSB", level="ev").drop("LIRF").contrib.sum(), t.xs("noADSB", level="ev").drop("LIRF").contrib.sum(),
    t.xs("LIRF", level="apt").contrib.sum(), t.contrib.sum()))

# ---------------------------------------------------------------- 3. LIRF no-NM delayed rows: classes by schedule gap
L = dep[(dep.ADEP_mvt == "LIRF") & dep.AOBT_3_flt.isna() & (dep.g > 10000)].copy()
L["cls"] = np.where((L.y - L.g).abs() <= 15, "copy", np.where((L.y > 85000) & (L.y < 89500), "shift", np.where(L.y <= 3600, "normal", "other")))
L["band"] = pd.cut(L.g, [10000, 14400, 20000, 30000, 50000, 60000, 70000, 90000, 2e5])
print("\n== 3. LIRF departures with no NM record, schedule gap > 10,000 s, 2025 (copy: BLOCK=SCHED; shift: label ~ +86,400 s)")
print(pd.crosstab(L.band, L.cls))

# ---------------------------------------------------------------- 4. exposure of the ranking-set tail
sub = pd.read_parquet(SUB).rename(columns={"TAXITIME_SEC_mvt": "pred"})
x = rk.merge(sub, on="MVT_ID_mvt")
x = x[(x.ADEP_mvt == "LIRF") & x.AOBT_3_flt.isna() & (x.g > 10000)].copy()
BANDS = [(10000, 14400), (14400, 20000), (20000, 30000), (30000, 50000), (50000, 1e9)]
cls_by_band = {b: L[(L.g > b[0]) & (L.g <= b[1])].cls.value_counts() for b in BANDS}
def probs(gv):
    for b in BANDS:
        if b[0] < gv <= b[1]:
            c = cls_by_band[b]; s = c.sum()
            return c.get("copy", 0) / s, c.get("normal", 0) / s, c.get("shift", 0) / s
x[["pc", "pn", "ps"]] = [probs(gv) for gv in x.g]
Y_SHIFT, N_TAXI = 87300.0, 1200.0                                          # shift ~ one day + a normal taxi
x["opt"] = x.pc * x.g + x.pn * N_TAXI + x.ps * Y_SHIFT
x["exp_sse"] = x.pc * (x.pred - x.g) ** 2 + x.pn * (x.pred - N_TAXI) ** 2 + x.ps * (x.pred - Y_SHIFT) ** 2
x["opt_sse"] = x.pc * (x.opt - x.g) ** 2 + x.pn * (x.opt - N_TAXI) ** 2 + x.ps * (x.opt - Y_SHIFT) ** 2
print(f"\n== 4. {len(x)} ranking rows (LIRF, no NM, gap > 10,000 s): expected MSE contribution {x.exp_sse.sum() / nt:,.0f} "
      f"(submission) vs {x.opt_sse.sum() / nt:,.0f} (class-mix optimum), i.e. irreducible with these classes")
six = x[x.g > 50000]
print(f"   six rows with gap > 50,000 s: irreducible {six.opt_sse.sum() / nt:,.0f} MSE  (~{np.sqrt(59815) - np.sqrt(59815 - six.opt_sse.sum() / nt):.1f} RMSE points at the current level)")

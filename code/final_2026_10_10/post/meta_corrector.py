"""Meta-corrector after the daily reconciliation: a LightGBM model of the remaining error of departures predicted <= 3000 s.

Inputs per departure: the prediction before and after the daily layer, the daily layer's long-row-only result, the day
update u (E[s | K] - typical day shift), take-off minus schedule / AOBT_3 / LOBT / EOBT_1, hour of take-off, airport, and
the base system's copy probability p and normal branch n. Target: y - prediction after the daily layer, clipped to
+-1800 s. Fitted on the 2025 month-out outputs of validation/daily_mo12.py (every 2025 departure predicted by a pipeline
that never saw its month). Added with weight 0.5.

2025, month held out (the model refitted without the scored month, on top of the daily layer):
all 12 months -0.246 RMSE, January + July -0.262, 11 of 12 months better (February +0.014).
With META_DIAG=1 (day-level diagnostics of the daily layer: EUROCONTROL count minus ours, published total minus the predicted
contributions before / after the layer, long departures that day, the departure's share) and META_LONG=1, trained on the
rule-consistent 2025 prediction: January + July -0.820, February + June -1.273, all 12 months -0.772, 12 of 12 months better.

Final configuration (README, "Meta-corrector"): META_LONG=1 META_DIAG=1 with the trajectory candidate (META_TRAJ25 / 26) and
the ADS-B sequence summaries (META_SEQ25 / 26), weights 0.9 / 0.3: January + July -1.473, February + June -2.238, all 12
months -1.463, 12 of 12 months better.

usage: python meta_corrector.py <submission.parquet> <daily sidecar.parquet> <rank_post.parquet> <movements.parquet>
                                <mo12 glob> <F_heads.parquet> <out.parquet>
environment: META_LONG, META_DIAG, META_PDD25, META_PDD26 (EUROCONTROL daily files), META_TRAJ25 (glob of held-out 2025
candidates), META_TRAJ26 (comma-separated production candidate files), META_SEQ25, META_SEQ26 (sequence summaries),
META_W, META_WL (weights)
"""
import sys, glob
import numpy as np, pandas as pd, lightgbm as lgb

sub_p, side_p, post_p, mov_p, mo12_glob, heads_p, out_p = sys.argv[1:8]
CAP_ELIG, CLIP = 3000.0, 1800.0
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daily_layer as DLy, day_diagnostics as DDg
LONG = os.environ.get("META_LONG", "0") == "1"      # second model for departures predicted above 3000 s (Rome hedge cells excluded)
DIAG = os.environ.get("META_DIAG", "0") == "1"      # day-level diagnostics of the daily reconciliation as features
PDD25, PDD26 = os.environ.get("META_PDD25", ""), os.environ.get("META_PDD26", "")
DDF = ["dd_dn", "dd_res_before", "dd_res_after", "dd_res_after_pf", "dd_nlong", "dd_share"]
CLIP_LONG = 14400.0
# blend weights: 0.5 / 0.3 without the day diagnostics (v37-v39); with them 0.9 / 0.3 (v40, public 224.86). With the sequence
# summaries the final configuration uses 1.0 / 0.5: 2025 month held out vs 0.9 / 0.3, January + July -0.125, February + June
# -0.366, all 12 months -0.165, 12 of 12 months better. With the ADS-B stand evidence the long-row weight is 0.6 (2025: January +
# July -0.036, February + June -0.106, 10 of 12 months better than 0.5; public v43 224.11 vs v42 224.28).
W = float(os.environ.get("META_W", "1.0" if os.environ.get("META_SEQ25") else ("0.9" if os.environ.get("META_DIAG", "0") == "1" else "0.5")))
W_LONG = float(os.environ.get("META_WL", "0.6" if os.environ.get("META_ADSB25") else ("0.5" if os.environ.get("META_SEQ25") else "0.3")))
FEATS = ["after", "before", "dlt", "lng", "u", "d", "gA", "gL", "gE", "hr", "apt", "p", "n", "an"]
if DIAG:
    FEATS = FEATS + DDF
# raw-trajectory head as inputs of the short-row model: candidate minus prediction after the daily layer, candidate minus the
# normal branch (missing without a usable ADS-B sequence). 2025 candidates come from the fold validator (trajectory models fitted
# without the scored month pair), ranking candidates are the production seeds averaged. With DIAG and LONG, 2025 month held out,
# weights 0.9 / 0.3: January + July -1.243, February + June -2.121, all 12 months -1.271, 12 of 12 months better than DIAG alone.
TRAJ25, TRAJ26 = os.environ.get("META_TRAJ25", ""), os.environ.get("META_TRAJ26", "")
TF = ["c_a", "c_n"] if TRAJ25 else []   # short-row model inputs beyond FEATS (the ADS-B stand evidence AB is added below)
# ADS-B sequence summaries (trajectory/sequence_summary.py; first surface / first move / last stop / queueing ...) and the first
# three minus the prediction after the daily layer, inputs of both models. With DIAG, LONG and TRAJ, 2025 month held out, weights
# 0.9 / 0.3: January + July -0.229, February + June -0.117, all 12 months -0.192 on top, 12 of 12 months better.
SEQ25, SEQ26 = os.environ.get("META_SEQ25", ""), os.environ.get("META_SEQ26", "")
# ADS-B stand evidence of adsb/adsb_match.py (left the stand / at the stand / first movement, s before take-off; uncertainties) and
# the time-like ones minus the prediction after the daily layer, short-row model only. On top of the configuration above, 2025
# month held out: January + July -0.109, February + June -0.111, all 12 months -0.126, 12 of 12 months better (in the long-row
# model it did not help: February + June +0.14).
AB25, AB26 = os.environ.get("META_ADSB25", ""), os.environ.get("META_ADSB26", "")
AB_T = ["ab_taxi_left", "ab_taxi_left_st", "ab_taxi_at_st", "ab_taxi_first"]
AB = (AB_T + ["ab_unc", "ab_unc_st", "ab_st_known", "ab_partial", "ab_gap_end"] + [c + "_ma" for c in AB_T]) if AB25 else []
SQ = ["sq_first_surf", "sq_first_move", "sq_last_stop", "sq_nsurf", "sq_occ18", "sq_dist0", "sq_last_air", "sq_stop18"]
if SEQ25:
    FEATS = FEATS + SQ + ["sq_first_surf_ma", "sq_first_move_ma", "sq_last_stop_ma"]
M = pd.read_parquet(mov_p, columns=["MVT_ID", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "AOBT_3_f", "LOBT_f", "EOBT_1_f"])
APTS = ["EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"]


def features(X):
    sec = lambda a: (X.MVT_TIME_UTC - a).dt.total_seconds()
    X = X.assign(d=sec(X.SCHED_TIME_UTC), gA=sec(X.AOBT_3_f), gL=sec(X.LOBT_f), gE=sec(X.EOBT_1_f),
                 hr=X.MVT_TIME_UTC.dt.hour + X.MVT_TIME_UTC.dt.minute / 60, apt=pd.Categorical(X.ADEP.astype(str), categories=APTS),
                 dlt=X.after - X.before, lng=X.long_only - X.before, an=X.after - X.n,
                 c_a=(X.candidate - X.after) if "candidate" in X else np.nan, c_n=(X.candidate - X.n) if "candidate" in X else np.nan,
                 **{f"{c}_ma": (X[c] - X.after) if c in X else np.nan for c in ["sq_first_surf", "sq_first_move", "sq_last_stop"] + AB_T}, ad=X.after / np.clip(sec(X.SCHED_TIME_UTC), 60, None))
    return X


# ---- fit on 2025
fs = glob.glob(mo12_glob)
T = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
T = T.merge(M, on="MVT_ID").merge(pd.read_parquet(heads_p, columns=["MVT_ID", "p", "n"]), on="MVT_ID", how="left")
if DIAG:
    T = T.merge(DDg.diag(T, DLy.daily_targets(PDD25, APTS)), on="MVT_ID", how="left")
if TF:
    Cd = pd.concat([pd.read_parquet(f) for f in glob.glob(TRAJ25)]).drop_duplicates("MVT_ID")
    T = T.merge(Cd[["MVT_ID", "candidate"]], on="MVT_ID", how="left")
if SEQ25:
    T = T.merge(pd.read_parquet(SEQ25), on="MVT_ID", how="left")
ABC = ["MVT_ID"] + AB_T + ["ab_unc", "ab_unc_st", "ab_st_known", "ab_partial", "ab_gap_end"]
if AB25:
    T = T.merge(pd.read_parquet(AB25, columns=ABC), on="MVT_ID", how="left")
T = features(T); tr = T[T.after <= CAP_ELIG]
short_model = lambda: lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=500, subsample=0.8,
                                        subsample_freq=1, colsample_bytree=0.8, reg_lambda=10, verbosity=-1, n_jobs=8, random_state=11)
long_model = lambda: lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.8, reg_lambda=20, verbosity=-1, n_jobs=8, random_state=11)
mdl = short_model()
mdl.fit(tr[FEATS + TF + AB], (tr.y - tr.after).clip(-CLIP, CLIP), categorical_feature=["apt"])
print(f"fitted on {len(tr):,} 2025 departures ({len(fs)} month files)")
rome_cell = lambda X: ((X.ADEP.astype(str) == "LIRF") & (X.AOBT_3_f.isna() | X.LOBT_f.isna()) & (X.d > 10000)).to_numpy()
if LONG:   # 2025 month held out: all 12 months -0.215, January + July -0.235, February + June -0.315, 11 of 12 months better
    FL = FEATS + ["ad"]; tl = T[(T.after > CAP_ELIG) & ~rome_cell(T)]
    mdl_l = long_model()
    mdl_l.fit(tl[FL], (tl.y - tl.after).clip(-CLIP_LONG, CLIP_LONG), categorical_feature=["apt"])
    print(f"long-row model fitted on {len(tl):,} 2025 departures")
MO12_OUT = os.environ.get("META_MO12_OUT", "")
if MO12_OUT:   # the same models refitted without each 2025 month: month-out 2025 prediction (input of post/evidence_rules.py)
    mo = T.MVT_TIME_UTC.dt.month.to_numpy(); es = (T.after <= CAP_ELIG).to_numpy(); elg = (T.after > CAP_ELIG).to_numpy() & ~rome_cell(T)
    ps = np.zeros(len(T)); pl = np.zeros(len(T))
    for m in range(1, 13):
        a, b = es & (mo != m), es & (mo == m); g = short_model().fit(T.loc[a, FEATS + TF + AB], (T.y - T.after)[a].clip(-CLIP, CLIP), categorical_feature=["apt"])
        ps[b] = g.predict(T.loc[b, FEATS + TF + AB])
        if LONG:
            a, b = elg & (mo != m), elg & (mo == m); g = long_model().fit(T.loc[a, FEATS + ["ad"]], (T.y - T.after)[a].clip(-CLIP_LONG, CLIP_LONG), categorical_feature=["apt"])
            pl[b] = g.predict(T.loc[b, FEATS + ["ad"]])
    v = np.maximum(T.after.to_numpy() + W * ps + W_LONG * pl, 0); gl = T.gL.to_numpy(); fin = np.isfinite(gl)
    v[fin] = np.clip(v[fin], np.maximum(gl[fin] - 3606, 0), gl[fin] + 3606)
    pd.DataFrame({"MVT_ID": T.MVT_ID.to_numpy(), "mo": mo, "y": T.y.to_numpy(), "pred": v}).to_parquet(MO12_OUT, index=False)
    k = lambda ms: np.isin(mo, ms); r = lambda a, ms: np.sqrt(np.mean((a[k(ms)] - T.y.to_numpy()[k(ms)]) ** 2))
    print("2025 month-out RMSE change: " + ", ".join(f"{n} {r(v, ms) - r(T.after.to_numpy(), ms):+.3f}" for n, ms in
          [("Jan+Jul", [1, 7]), ("Feb+Jun", [2, 6]), ("all", list(range(1, 13)))]))
# ---- apply to the ranking rows
S = pd.read_parquet(sub_p); ids = S.MVT_ID_mvt.astype("int64")
X = pd.DataFrame({"MVT_ID": ids.to_numpy()}).merge(pd.read_parquet(side_p), on="MVT_ID", how="left").merge(M, on="MVT_ID", how="left")
X = X.merge(pd.read_parquet(post_p, columns=["MVT_ID", "p", "n"]), on="MVT_ID", how="left")
assert len(X) == len(S) and X.after.notna().all()
if DIAG:
    X = X.merge(DDg.diag(X, DLy.daily_targets(PDD26, APTS)), on="MVT_ID", how="left"); assert len(X) == len(S)
if TF:
    Ts = [pd.read_parquet(f).set_index("MVT_ID").candidate for f in TRAJ26.split(",")]
    X = X.merge(pd.concat(Ts, axis=1).mean(axis=1).rename("candidate").reset_index(), on="MVT_ID", how="left"); assert len(X) == len(S)
    print(f"trajectory candidate on {X.candidate.notna().mean():.3f} of ranking rows")
if SEQ26:
    X = X.merge(pd.read_parquet(SEQ26), on="MVT_ID", how="left"); assert len(X) == len(S)
if AB26:
    X = X.merge(pd.read_parquet(AB26, columns=ABC), on="MVT_ID", how="left"); assert len(X) == len(S)
    print(f"ADS-B sequence summaries on {X.sq_nsurf.notna().mean():.3f} of ranking rows")
X = features(X)
cur = S.TAXITIME_SEC_mvt.to_numpy(float)
el = (cur <= CAP_ELIG)
corr = np.zeros(len(X)); corr[el] = mdl.predict(X.loc[el, FEATS + TF + AB])
if LONG:
    ell = (cur > CAP_ELIG) & ~rome_cell(X)
    corr_l = np.zeros(len(X)); corr_l[ell] = mdl_l.predict(X.loc[ell, FEATS + ["ad"]]); corr = corr + (W_LONG / W) * corr_l
    print(f"long-row correction on {ell.sum():,} rows; RMS {W_LONG * np.sqrt(np.mean(corr_l[ell] ** 2)):.0f} s")
new = np.maximum(cur + W * corr, 0)
gL = X.gL.to_numpy(); fin = np.isfinite(gL)
new[fin] = np.clip(new[fin], np.maximum(gL[fin] - 3606, 0), gL[fin] + 3606)          # LOBT window, as in final_rules.py
out = S[["MVT_ID_mvt"]].copy(); out["TAXITIME_SEC_mvt"] = np.round(new).astype("int32")
out.to_parquet(out_p, index=False)
dd = out.TAXITIME_SEC_mvt.to_numpy(float) - cur
print(f"meta-corrector on {el.sum():,} rows; RMS change {np.sqrt(np.mean(dd ** 2)):.1f} s, mean {dd.mean():+.2f} s; by airport",
      {a: round(float(np.sqrt(np.mean(dd[X.ADEP.astype(str).to_numpy() == a] ** 2))), 1) for a in APTS})

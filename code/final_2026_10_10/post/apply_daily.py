"""Apply the daily reconciliation layer (daily_layer.py) to a submission file.

Priors and ordinary-row loadings are fitted on the 2025 out-of-fold prediction of the final pipeline (system F after the
stacker; every 2025 departure) and EUROCONTROL's 2025 daily file; the layer then uses the 2026 daily file on the ranking rows.
The ranking file's take-off times carry a re-drawn +-12 s jitter, so each flight adds 7 s of noise to the day's equation.
Afterwards the LOBT window and the caps of final_rules.py are re-applied, then rounding as in every scored file.

usage: python apply_daily.py <submission.parquet> <movements.parquet> <pdd_2025.csv> <pdd_2026.csv> <oof_dir> <out.parquet>
  oof_dir: holds F_val_prestack.parquet and stack_jj/cv_oof.parquet (2025 out-of-fold prediction, labels)
"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daily_layer as DL

sub_p, mov_p, p25, p26, oof, out_p = sys.argv[1:7]
JITTER = 7.0
M = pd.read_parquet(mov_p, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f", "AOBT_3_f", "split", "FLIGHT_RULE"])
# ---- fit on 2025
P_ = pd.read_parquet(f"{oof}/F_val_prestack.parquet"); C = pd.read_parquet(f"{oof}/stack_jj/cv_oof.parquet"); V = P_.merge(C, on="MVT_ID")
pred = V.final.to_numpy(); mv = (V.apt != "LIRF").to_numpy() & (pred <= 3000)
s = pred.copy(); s[mv] = np.maximum(pred[mv] + 0.5 * V["corr"].to_numpy()[mv], 0)
f25 = DL.frame(M[M.MVT_ID.isin(V.MVT_ID)], V.MVT_ID, s); y25 = V.set_index("MVT_ID").y.reindex(f25.MVT_ID).to_numpy()
T25 = DL.daily_targets(p25, f25.apt.unique())
P = DL.fit(f25, y25, T25)
mo = pd.to_datetime(f25.day).dt.month.to_numpy(); smp = np.isin(mo, [1, 4, 7, 10])
fs = f25[smp].reset_index(drop=True); _, Es = DL.apply(fs, T25, P, B=None)
B = DL.fit_loadings(fs, y25[smp], Es, P)
# ---- apply on the ranking rows
S = pd.read_parquet(sub_p); ids = S.MVT_ID_mvt.astype("int64").to_numpy(); v0 = S.TAXITIME_SEC_mvt.to_numpy(float)
T26 = DL.daily_targets(p26, f25.apt.unique())
f = DL.frame(M, ids, v0)
new_long, _ = DL.apply(f, T26, P, B=None, jitter=JITTER)
new, Es = DL.apply(f, T26, P, B=B, jitter=JITTER)
# sidecar for the meta-corrector (post/meta_corrector.py): the same quantities validation/daily_mo12.py saves for 2025
pd.DataFrame({"MVT_ID": ids, "before": v0, "long_only": new_long, "after": new, "u": Es - f.apt.map({a: P[a]["s_loc"] for a in P}).to_numpy()}
             ).to_parquet(out_p.replace(".parquet", "_daily_sidecar.parquet"), index=False)
# caps of final_rules.py step 5 (Rome hedge / tail cells exempt from the d cap), then rounding
m = M.set_index("MVT_ID").loc[ids]
d = f.d.to_numpy(); rome_cell = (f.apt.to_numpy() == "LIRF") & (m.AOBT_3_f.isna() | m.LOBT_f.isna()).to_numpy() & (d > 10000)
new = np.where((d > 7200) & (new > d) & ~rome_cell, d, new)
new = np.where(np.isin(f.apt.to_numpy(), ["LEMD", "LEBL"]) & (new > 3604), 3604, new)
out = S[["MVT_ID_mvt"]].copy(); out["TAXITIME_SEC_mvt"] = np.maximum(np.round(new), 0).astype("int32")
assert len(out) == len(S) and out.notna().all().all()
out.to_parquet(out_p, index=False)
dd = out.TAXITIME_SEC_mvt.to_numpy(float) - v0
rep = dict(rows=len(out), moved=int((dd != 0).sum()), rms_change=float(np.sqrt(np.mean(dd ** 2))), mean_change=float(dd.mean()),
           loadings={"_".join(str(x) if not isinstance(x, bool) else ("delayed" if x else "other") for x in k): round(v, 3) for k, v in B.items()},
           by_airport_rms={a: round(float(np.sqrt(np.mean(dd[f.apt.to_numpy() == a] ** 2))), 1) for a in sorted(f.apt.unique())})
print(json.dumps(rep, indent=1))

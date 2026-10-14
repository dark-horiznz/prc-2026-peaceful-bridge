"""Rome long-row re-solve after the meta-corrector (step B9b).

The daily layer (step B6) settles Rome's (LIRF) long departures (d > 1 h) through each day's published delay total, but it runs
before the meta-corrector, so the day equation is built from the ordinary departures' pre-corrector predictions. This step solves
the Rome airport-days again with the same priors and parameters: long departures keep their pre-daily prior (the daily
sidecar's "before"), ordinary departures enter with the meta-corrected prediction. Each Rome long departure then moves half way
to its new posterior mean. Only LIRF departures with d > 1 h change.

2025, month held out (layer parameters fitted without the scored month), against the meta-corrector's output:
w 0.5, without the 24 h date-shift rows (label > 80,000 s): January + July -0.496, February + June -0.323, all 12 months
-0.294, 10 of 12 months better; all rows: -0.411 / +0.053 / -0.197, 9 of 12. Full weight (1.0) gains more on January + July
but fewer months improve (9 of 12; all rows 8 of 12).

usage: python rome_resolve.py <meta_out.parquet> <daily sidecar.parquet> <movements.parquet> <pdd_2025.csv> <pdd_2026.csv>
                              <oof_dir> <out.parquet>
"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import daily_layer as DL

sub_p, side_p, mov_p, p25, p26, oof, out_p = sys.argv[1:8]
W_RESOLVE, JITTER = 0.5, 7.0
M = pd.read_parquet(mov_p, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f", "AOBT_3_f", "split", "FLIGHT_RULE"])
# ---- layer parameters exactly as in apply_daily.py (2025 out-of-fold prediction of the final pipeline)
P_ = pd.read_parquet(f"{oof}/F_val_prestack.parquet"); C = pd.read_parquet(f"{oof}/stack_jj/cv_oof.parquet"); V = P_.merge(C, on="MVT_ID")
pred = V.final.to_numpy(); mv = (V.apt != "LIRF").to_numpy() & (pred <= 3000)
s = pred.copy(); s[mv] = np.maximum(pred[mv] + 0.5 * V["corr"].to_numpy()[mv], 0)
f25 = DL.frame(M[M.MVT_ID.isin(V.MVT_ID)], V.MVT_ID, s); y25 = V.set_index("MVT_ID").y.reindex(f25.MVT_ID).to_numpy()
P = DL.fit(f25, y25, DL.daily_targets(p25, f25.apt.unique()))
# ---- Rome days of the ranking rows
S = pd.read_parquet(sub_p); ids = S.MVT_ID_mvt.astype("int64").to_numpy(); cur = S.TAXITIME_SEC_mvt.to_numpy(float)
side = pd.read_parquet(side_p).set_index("MVT_ID").reindex(ids)
m = M[M.PHASE == "DEP"].set_index("MVT_ID").reindex(ids)
d = (m.MVT_TIME_UTC - m.SCHED_TIME_UTC).dt.total_seconds().to_numpy(); lirf = (m.ADEP.astype(str) == "LIRF").to_numpy()
mix = np.where(d > DL.LONG_D, side.before.to_numpy(), cur)
k = lirf
f = DL.frame(M, ids[k], mix[k])
new_long, _ = DL.apply(f, DL.daily_targets(p26, ["LIRF"]), P, B=None, jitter=JITTER)
pos = pd.Series(np.flatnonzero(k), index=ids[k]); nl = np.full(len(ids), np.nan); nl[pos.reindex(f.MVT_ID).to_numpy()] = new_long
sel = lirf & (d > DL.LONG_D) & np.isfinite(nl)
new = cur.copy(); new[sel] = cur[sel] + W_RESOLVE * (nl[sel] - cur[sel])
gL = (m.MVT_TIME_UTC - m.LOBT_f).dt.total_seconds().to_numpy(); fin = np.isfinite(gL)
new[fin] = np.clip(new[fin], np.maximum(gL[fin] - 3606, 0), gL[fin] + 3606)
out = S[["MVT_ID_mvt"]].copy(); out["TAXITIME_SEC_mvt"] = np.maximum(np.round(new), 0).astype("int32")
assert len(out) == len(S) and out.notna().all().all()
out.to_parquet(out_p, index=False)
dd = out.TAXITIME_SEC_mvt.to_numpy(float) - cur
print(json.dumps(dict(rome_long_rows=int(sel.sum()), rows_changed=int((dd != 0).sum()), rms_change_all=round(float(np.sqrt(np.mean(dd ** 2))), 2),
                      rms_change_moved=round(float(np.sqrt(np.mean(dd[sel] ** 2))), 1), mean_change_moved=round(float(dd[sel].mean()), 1),
                      max_change=round(float(np.abs(dd).max()), 1)), indent=1))

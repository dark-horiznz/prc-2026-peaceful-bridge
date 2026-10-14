"""Rome no-NM tail patch v2 (5 Oct evening).  For LIRF departures without an NM record (gap = takeoff - schedule):
  10,000 < gap <= 14,400 s : pred = 0.5 * incoming prediction + 0.5 * head mixture (p = mean(p_head, p_logloss) of the 12-month
                             Rome head, n = head's own normal taxi).  Jan+Jul 2025: blend P 0.848 -> mix 0.729 bn (51 rows).
  14,400 < gap <= 25,000 s : pred = p*gap + (1-p)*n with p = 0.5*p_head_avg + 0.5*p_band_x_cross (Dirichlet prior 0.7 on 3 pseudo
                             rows, per band 14.4-20k / 20-25k and date-cross; v14 style).  12 months OOF: 14.4-20k 2.41 -> 1.92 bn
                             vs band x cross alone, 20-25k 0.76 -> 0.68; Jan+Jul: 1.00 (copy rule) -> 0.76.
Rows of the LIRF arrival rule are never touched (disjoint on the 2026 data).
usage: python tail_patch.py <in.parquet> <out.parquet>"""
import sys, numpy as np, pandas as pd
inp, outp = sys.argv[1:3]
A = pd.read_parquet("<scratch>", columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f", "AOBT_3_f", "TAXITIME_SEC", "split", "BLOCK_TIME_UTC"])
d = A[(A.PHASE == "DEP") & (A.ADEP == "LIRF") & A.LOBT_f.isna()].copy()
d["g"] = (d.MVT_TIME_UTC - d.SCHED_TIME_UTC).dt.total_seconds()
loc = lambda s: s.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome")
est = d.MVT_TIME_UTC - pd.Timedelta(minutes=17)
d["cross"] = (loc(est).dt.normalize().dt.tz_localize(None) - loc(d.SCHED_TIME_UTC).dt.normalize().dt.tz_localize(None)).dt.days.clip(0, 1)
d["cp"] = ((d.BLOCK_TIME_UTC - d.SCHED_TIME_UTC).dt.total_seconds().abs() <= 6)
def pbx_of(lo, hi):
    tr = d[(d.split == "train") & (d.g > lo) & (d.g <= hi)]
    return {cr: (tr[tr.cross == cr].cp.sum() + 0.7 * 3) / ((tr.cross == cr).sum() + 3) for cr in (0, 1)}
pbx_a, pbx_b = pbx_of(14400, 20000), pbx_of(20000, 25000)
H = pd.read_parquet("<project_root>/research_gap_2026_10_04/rome/rome_head_test.parquet")
r = d[(d.split == "rank") & (d.g > 10000) & (d.g <= 25000)].merge(H[["MVT_ID", "p_head", "p_logloss", "n_own"]], on="MVT_ID", how="left")
assert r.p_head.notna().all()
S = pd.read_parquet(inp); ids = S.MVT_ID_mvt.astype("int64")
cur = r.MVT_ID.map(dict(zip(ids, S.TAXITIME_SEC_mvt.to_numpy().astype(float))))
pa = 0.5 * (r.p_head + r.p_logloss)
pb = np.where(r.g <= 20000, r.cross.map(pbx_a), r.cross.map(pbx_b))
p = np.where(r.g <= 14400, pa, 0.5 * pa + 0.5 * pb)
mix = p * r.g + (1 - p) * r.n_own
r["new"] = np.where(r.g <= 14400, 0.5 * cur + 0.5 * mix, mix)
new = ids.map(r.set_index("MVT_ID").new); hit = new.notna().to_numpy()
old = S.TAXITIME_SEC_mvt.to_numpy().astype(float); vals = old.copy(); vals[hit] = new[hit].to_numpy()
out = S.copy(); out["TAXITIME_SEC_mvt"] = np.maximum(np.round(vals), 0).astype(S.TAXITIME_SEC_mvt.dtype)
assert out.MVT_ID_mvt.equals(S.MVT_ID_mvt) and out.dtypes.equals(S.dtypes) and out.notna().all().all()
out.to_parquet(outp, index=False)
show = r.assign(old=ids[hit].map(dict(zip(ids, old))).values if False else r.MVT_ID.map(dict(zip(ids, old))), p=p)[["MVT_ID", "g", "cross", "p", "n_own", "old", "new"]]
print(show.round(3).to_string()); print("band x cross priors 14.4-20k:", pbx_a, "20-25k:", pbx_b)
d2 = vals[hit] - old[hit]; print(f"rows changed {hit.sum()}; RMS change {np.sqrt((d2 ** 2).mean()):.0f} s; sum sq change {np.sum(d2 ** 2) / len(S):.0f} MSE-equivalent")

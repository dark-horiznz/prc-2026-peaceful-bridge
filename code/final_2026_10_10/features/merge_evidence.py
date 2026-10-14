"""Merge the served evidence datasets (2025 + Jan/Jul 2026 rows, as used to train the models) with the evidence built
for the final ranking file, and report coverage per month.

usage: python merge_evidence.py <work_dir> <data_dir>
  <work_dir>/adsb/export/adsb_features.parquet, <work_dir>/opdi/opdi_features.parquet, <work_dir>/context_rank.parquet
  <data_dir>/prc-adsb-features-v2/adsb_features.parquet, prc-opdi-features/opdi_features.parquet,
  prc-context-features/context_features.parquet
Rules: training departures (2025) keep the served values the models were trained on; every ranking departure takes the
values recomputed from the final ranking file.  The final release re-drew the +-6 s jitter of every take-off / landing and
in-block time (January / July rows included), so evidence measured relative to the take-off record must be recomputed;
the recomputation uses the same code and the same 425-day stand map as the served values.  Writes <work_dir>/evidence/{adsb,opdi,context}_features.parquet.
"""
import os, sys
import pandas as pd

W, DD = sys.argv[1:3]
M = pd.read_parquet(f"{W}/movements.parquet", columns=["MVT_ID", "PHASE", "MVT_TIME_UTC", "split"])
dep = M[M.PHASE == "DEP"].copy(); dep["ym"] = dep.MVT_TIME_UTC.dt.strftime("%Y-%m")
os.makedirs(f"{W}/evidence", exist_ok=True)


rank_ids = set(dep.loc[dep.split == "rank", "MVT_ID"])
def merge(served, new, name):
    s = pd.read_parquet(served); n = pd.read_parquet(new)
    assert s.MVT_ID.is_unique and n.MVT_ID.is_unique and list(s.columns) == list(n.columns), name
    out = pd.concat([s[~s.MVT_ID.isin(rank_ids)], n[n.MVT_ID.isin(rank_ids)]], ignore_index=True)
    out = out[out.MVT_ID.isin(dep.MVT_ID)]
    return out


ab = merge(f"{DD}/prc-adsb-features-v2/adsb_features.parquet", f"{W}/adsb/export/adsb_features.parquet", "adsb")
op = merge(f"{DD}/prc-opdi-features/opdi_features.parquet", f"{W}/opdi/opdi_features.parquet", "opdi")
cs = pd.read_parquet(f"{DD}/prc-context-features/context_features.parquet"); cr = pd.read_parquet(f"{W}/context_rank.parquet")
assert list(cs.columns) == list(cr.columns)
cx = pd.concat([cs[~cs.MVT_ID.isin(rank_ids)], cr], ignore_index=True)
cx = cx[cx.MVT_ID.isin(dep.MVT_ID)]
for frame, name in [(ab, "adsb"), (op, "opdi"), (cx, "context")]:
    assert frame.MVT_ID.is_unique
    frame.to_parquet(f"{W}/evidence/{name}_features.parquet", index=False, compression="zstd")
# coverage by month: the final months should look like Jan / Jul 2026
d = dep[["MVT_ID", "ym", "split"]]
d = d.merge(ab[["MVT_ID", "ab_matched", "ab_partial", "ab_st_known"]], on="MVT_ID", how="left") \
     .merge(op[["MVT_ID", "op_linked", "op_taxi_twy1"]], on="MVT_ID", how="left").merge(cx[["MVT_ID", "cx_rw_group_n"]], on="MVT_ID", how="left")
rep = d.groupby(d.ym.where(d.split == "rank", "2025")).agg(
    departures=("MVT_ID", "size"), adsb_matched=("ab_matched", "mean"), adsb_partial=("ab_partial", "mean"),
    stand_known=("ab_st_known", "mean"), opdi_linked=("op_linked", "mean"), opdi_taxiway=("op_taxi_twy1", lambda s: s.notna().mean()),
    context=("cx_rw_group_n", lambda s: s.notna().mean()))
print(rep.round(3).to_string())
rep.to_csv(f"{W}/evidence/coverage_by_month.csv")

"""Movement table shared by every feature producer (same conventions as the notebooks' load_all).

usage: python movements.py <data_dir> <out.parquet> [--rank final_ranking.parquet[,ranking.parquet]] [--template final_submitting.parquet]

<data_dir> holds the twelve training_2025-*.parquet files and the ranking file (default final_ranking.parquet:
Jan + Feb + Jun + Jul 2026).  Column suffixes _mvt are dropped and _flt -> _f, MVT_ID is int64, times become naive UTC
datetime64[us], text columns pandas' default str dtype, and split = "train" / "rank".  Departure labels of the ranking file are
blank in the official data; this script asserts it.
"""
import argparse, glob, os
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("data_dir"); ap.add_argument("out"); ap.add_argument("--rank", default="final_ranking.parquet")
ap.add_argument("--template", default="final_submitting.parquet")
args = ap.parse_args()
fs = sorted(glob.glob(os.path.join(args.data_dir, "**", "training_2025-*.parquet"), recursive=True))
assert len(fs) == 12, fs
parts = []
for name in args.rank.split(","):         # several ranking files (e.g. final + original): first one wins on shared IDs
    hit = sorted(glob.glob(os.path.join(args.data_dir, "**", name), recursive=True))
    assert len(hit) == 1, (name, hit)
    parts.append(pd.read_parquet(hit[0]))
rk = parts[0]
for extra in parts[1:]:
    shared = extra[extra.MVT_ID_mvt.isin(rk.MVT_ID_mvt)]
    if len(shared):
        a = rk.set_index("MVT_ID_mvt").loc[shared.MVT_ID_mvt, ["MVT_TIME_UTC_mvt", "PHASE_mvt"]]
        assert (a.MVT_TIME_UTC_mvt.to_numpy() == shared.MVT_TIME_UTC_mvt.to_numpy()).all(), "ranking files disagree on shared rows"
    rk = pd.concat([rk, extra[~extra.MVT_ID_mvt.isin(rk.MVT_ID_mvt)]], ignore_index=True)
tr = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True); tr["split"] = "train"
rk["split"] = "rank"
df = pd.concat([tr, rk], ignore_index=True)
df.columns = [c.replace("_mvt", "") if c.endswith("_mvt") else c.replace("_flt", "_f") for c in df.columns]
df["MVT_ID"] = df["MVT_ID"].astype("int64")
assert df.MVT_ID.is_unique
for c in df.columns:
    if pd.api.types.is_datetime64_any_dtype(df[c]):
        s = df[c]
        if getattr(s.dt, "tz", None) is not None:
            s = s.dt.tz_convert("UTC").dt.tz_localize(None)
        df[c] = s.astype("datetime64[us]")   # text columns keep pandas' default "str" dtype (NaN for missing), as the research cache
dep_rank = (df.split == "rank") & (df.PHASE == "DEP")
assert df.loc[dep_rank, "TAXITIME_SEC"].isna().all() and df.loc[dep_rank, "BLOCK_TIME_UTC"].isna().all(), "ranking labels not blank"
tp = sorted(glob.glob(os.path.join(args.data_dir, "**", args.template), recursive=True))
if tp:
    t = pd.read_parquet(tp[0]); tid = set(t.MVT_ID_mvt.astype("int64"))
    dep_ids = set(df.loc[dep_rank, "MVT_ID"])
    assert tid <= dep_ids, f"{len(tid - dep_ids)} template IDs are not ranking departures"
    print(f"template {os.path.basename(tp[0])}: {len(tid):,} IDs, all ranking departures ({len(dep_ids):,})")
df.to_parquet(args.out, index=False)
ym = df.MVT_TIME_UTC.dt.strftime("%Y-%m")
print(f"wrote {args.out}: {len(df):,} movements")
print(pd.crosstab(ym.where(df.split == "rank", "2025"), df.PHASE).to_string())

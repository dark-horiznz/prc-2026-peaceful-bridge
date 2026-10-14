"""Label-free context features (cx_*) for departures, with the exact code behind the served dataset prc-context-features.

usage: python context_features.py <movements.parquet> <out.parquet> [--months 2026-02,2026-06]

<movements.parquet>: every movement available (both phases, all airports), columns without the _mvt / _flt suffixes
(_flt -> _f), times as naive UTC datetime64[us] (see final_2026_10_10/features/movements.py).
Departures of the listed months (default: all) get features; all arrivals are used for the nearest-arrival block.

Functions are imported unchanged from research_jump_2026_10_05/codex_residuals/residual_feature_research.py
(runway order/queue block + arrival/turn block = the 51 cx_* columns).  Note on units: that code converts
datetime64[us] with int64 / 1e9, so time differences are in units of 1,000 s and the +-5..30 min runway window
counts span whole days.  The served features (and therefore every trained model) use exactly these values, so they
are reproduced as they are, not "fixed".
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "research_jump_2026_10_05", "codex_residuals"))
import residual_feature_research as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("movements"); ap.add_argument("out"); ap.add_argument("--months", default="")
args = ap.parse_args()
t0 = time.time()
df = pd.read_parquet(args.movements, columns=[c for c in R.MOVEMENT_COLS if c != "split"])
for col in ["MVT_TIME_UTC", "BLOCK_TIME_UTC", *R.TIME_COLS]:
    df[col] = pd.to_datetime(df[col], errors="coerce")
    assert str(df[col].dtype) == "datetime64[us]", (col, df[col].dtype)   # the served unit
dep = df[(df["PHASE"].eq("DEP")) & (df["ADEP"].isin(R.AIRPORTS))].copy()
arr = df[(df["PHASE"].eq("ARR")) & (df["ADES"].isin(R.AIRPORTS))].copy()
del df
if args.months:
    ym = dep.MVT_TIME_UTC.dt.strftime("%Y-%m")
    dep = dep[ym.isin(args.months.split(","))]
dep = dep.reset_index(drop=True)
dep["apt"] = dep["ADEP"]
dep["day"] = dep["MVT_TIME_UTC"].dt.date.astype(str)
dep["mvt_sec"] = R.sec(dep["MVT_TIME_UTC"]).astype("float64")
for col in R.TIME_COLS:
    safe = col.lower().replace("_time_utc", "").replace("_f", "")
    dep[f"{safe}_sec"] = R.sec(dep[col]).astype("float64")
dep = pd.concat([dep, R.stand_area_features(dep["STAND"])], axis=1)
print(f"departures {len(dep):,} | arrivals {len(arr):,}", flush=True)

ro, ro_cols = R.add_order_features(dep, ["apt", "day", "RUNWAY"], ["sched_sec", "lobt_sec", "iobt_sec", "eobt_1_sec", "aobt_3_sec"], "rw")
rc, rc_cols = R.add_group_window_counts(dep, ["apt", "day", "RUNWAY"], "mvt_sec", "rw", [5, 10, 15, 30])
af, af_cols = R.nearest_arrival_features(dep, arr)
out = pd.concat([dep[["MVT_ID"]].reset_index(drop=True), ro.reset_index(drop=True), rc.reset_index(drop=True), af.reset_index(drop=True)], axis=1)
out = out.rename(columns={c: "cx_" + c for c in out.columns if c != "MVT_ID"})
out["MVT_ID"] = out.MVT_ID.astype("int64")
assert out.MVT_ID.is_unique
for c in out.columns[1:]:
    out[c] = out[c].astype("float32")
out.to_parquet(args.out, index=False, compression="zstd")
print(f"wrote {args.out}: {len(out):,} rows x {out.shape[1] - 1} cx_* columns in {time.time() - t0:.0f}s", flush=True)

#!/usr/bin/env python3
"""Residual feature search for the PRC 2026 taxi-out challenge.

This script is intentionally local-only. It reads the supplied parquet files,
builds label-free candidate features for target-airport departures, evaluates
day-grouped LightGBM residual corrections on Jan+Jul 2025 ordinary rows, and
writes compact result artifacts into the current working directory.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.model_selection import GroupKFold


PYTHON_NOTE = "Run with <project_root>/.venv/bin/python"
ALL_PATH = Path("<scratch>")
VAL_PATH = Path("<scratch>")
ADSB_PATH = Path(
    "<scratch>"
    "6374282e-a56e-4c46-b540-df32154fdb80/scratchpad/adsb_full/features_425_v2.parquet"
)

AIRPORTS = ["EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"]
PRIORITY_AIRPORTS = ["LTFM", "LFPG", "EGLL", "LEBL", "LEMD", "EDDF", "EDDM", "EHAM", "LIRF", "LSZH"]

TIME_COLS = ["SCHED_TIME_UTC", "LOBT_f", "IOBT_f", "EOBT_1_f", "AOBT_3_f", "ARVT_1_f", "ARVT_3_f"]

MOVEMENT_COLS = [
    "MVT_ID",
    "FLIGHT_ID",
    "FLIGHT",
    "FLIGHT_RULE",
    "ADEP",
    "ADES",
    "PHASE",
    "MVT_TIME_UTC",
    "BLOCK_TIME_UTC",
    "SCHED_TIME_UTC",
    "AIRCRAFT_TYPE",
    "RUNWAY",
    "STAND",
    "TAXITIME_SEC",
    "LOBT_f",
    "CALLSIGN_f",
    "MARKET_SEGMENT_f",
    "IOBT_f",
    "FLIGHT_TYPE_f",
    "AIRCRAFT_TYPE_f",
    "WK_TBL_CAT_f",
    "AIRCRAFT_OPERATOR_f",
    "EOBT_1_f",
    "ARVT_1_f",
    "AOBT_3_f",
    "ARVT_3_f",
    "split",
]

ADSB_COLS = [
    "MVT_ID",
    "match_cs",
    "gs_first",
    "rest_dur",
    "path_left",
    "first_to_takeoff",
    "t_at_stand",
    "t_left",
    "prev_landing",
    "prev_inblock",
    "n_pts",
    "max_gap",
    "dt_takeoff",
    "taxi_left",
    "taxi_at_stand",
    "taxi_first",
    "turn_min",
    "partial",
    "gap_end",
    "st_known",
    "st_dist_min",
    "d_first_st",
    "d_rest_st",
    "t_at_st",
    "t_left_st",
    "taxi_at_st",
    "taxi_left_st",
    "unc_st",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sec(s: pd.Series) -> pd.Series:
    """Datetime series to unix seconds as float, preserving NaT as NaN."""
    return s.astype("int64").where(s.notna(), np.nan) / 1_000_000_000.0


def as_str(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("__NA__").astype(str)


def stand_area_features(stand: pd.Series) -> pd.DataFrame:
    raw = as_str(stand)
    alpha = raw.str.extract(r"^([A-Za-z]+)", expand=False).fillna("__")
    digits = raw.str.extract(r"^[A-Za-z]*([0-9]+)", expand=False).fillna("")
    area1 = (alpha.str[:1] + digits.str[:1]).replace("", "__")
    area2 = raw.str[:2].replace("", "__")
    return pd.DataFrame({"stand_alpha": alpha, "stand_area1": area1, "stand_area2": area2})


def add_time_features(dep: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    log("building time/NM delta features")
    feats = dep[["MVT_ID", "apt", "day", "split"]].copy()
    t = sec(dep["MVT_TIME_UTC"]).to_numpy()
    feats["dep_hour"] = dep["MVT_TIME_UTC"].dt.hour.astype("int16")
    feats["dep_dow"] = dep["MVT_TIME_UTC"].dt.dayofweek.astype("int16")
    feats["dep_month"] = dep["MVT_TIME_UTC"].dt.month.astype("int16")
    feats["dep_minute_of_day"] = (dep["MVT_TIME_UTC"].dt.hour * 60 + dep["MVT_TIME_UTC"].dt.minute).astype("int16")
    numeric = ["dep_hour", "dep_dow", "dep_month", "dep_minute_of_day"]
    cats: list[str] = []

    for col in TIME_COLS:
        safe = col.lower().replace("_time_utc", "").replace("_f", "")
        vals = sec(dep[col]).to_numpy()
        delta = t - vals
        feats[f"t_minus_{safe}"] = delta.astype("float32")
        feats[f"{safe}_missing"] = pd.isna(dep[col]).astype("int8")
        numeric += [f"t_minus_{safe}", f"{safe}_missing"]

    for a, b in [("LOBT_f", "SCHED_TIME_UTC"), ("IOBT_f", "LOBT_f"), ("EOBT_1_f", "LOBT_f"), ("AOBT_3_f", "LOBT_f")]:
        an = a.lower().replace("_f", "").replace("_time_utc", "")
        bn = b.lower().replace("_f", "").replace("_time_utc", "")
        feats[f"{an}_minus_{bn}"] = (sec(dep[a]) - sec(dep[b])).astype("float32")
        numeric.append(f"{an}_minus_{bn}")

    aobt_delta_min = np.rint(feats["t_minus_aobt_3"] / 60.0)
    feats["aobt3_plateau_min"] = aobt_delta_min.clip(-300, 600).astype("float32")
    feats["ltfm_aobt_default_19_20_24_25"] = (
        (dep["apt"].eq("LTFM")) & (aobt_delta_min.isin([19, 20, 24, 25]))
    ).astype("int8")
    numeric += ["aobt3_plateau_min", "ltfm_aobt_default_19_20_24_25"]
    return feats, numeric, cats


def add_group_window_counts(
    base: pd.DataFrame,
    group_cols: list[str],
    time_col: str,
    prefix: str,
    windows_min: list[int],
) -> tuple[pd.DataFrame, list[str]]:
    out_arrays: dict[str, np.ndarray] = {}
    t_all = base[time_col].to_numpy(np.float64)
    for w in windows_min:
        out_arrays[f"{prefix}_cnt_pm{w}m"] = np.zeros(len(base), dtype=np.int16)

    for _, idx in base.groupby(group_cols, sort=False, observed=True).groups.items():
        idx = np.fromiter(idx, dtype=np.int64)
        tt = t_all[idx]
        ok = np.isfinite(tt)
        if ok.sum() == 0:
            continue
        ord_idx = idx[ok][np.argsort(tt[ok], kind="mergesort")]
        arr = t_all[ord_idx]
        for w in windows_min:
            lo = np.searchsorted(arr, arr - w * 60.0, side="left")
            hi = np.searchsorted(arr, arr + w * 60.0, side="right")
            out_arrays[f"{prefix}_cnt_pm{w}m"][ord_idx] = (hi - lo - 1).astype(np.int16)

    out = pd.DataFrame(out_arrays)
    cols = list(out.columns)
    return out, cols


def add_order_features(
    dep: pd.DataFrame,
    group_cols: list[str],
    time_fields: list[str],
    prefix: str,
    local_ks: tuple[int, ...] = (5, 10),
) -> tuple[pd.DataFrame, list[str]]:
    log(f"building order features for {prefix}")
    n = len(dep)
    out = pd.DataFrame(index=dep.index)
    t = dep["mvt_sec"].to_numpy(np.float64)
    out[f"{prefix}_group_n"] = np.zeros(n, dtype=np.int16)
    out[f"{prefix}_takeoff_rank_frac"] = np.full(n, np.nan, dtype=np.float32)
    out[f"{prefix}_gap_prev"] = np.full(n, np.nan, dtype=np.float32)
    out[f"{prefix}_gap_next"] = np.full(n, np.nan, dtype=np.float32)
    for field in time_fields:
        out[f"{prefix}_{field}_rank_minus_tko"] = np.full(n, np.nan, dtype=np.float32)
        out[f"{prefix}_{field}_rank_abs"] = np.full(n, np.nan, dtype=np.float32)
        for k in local_ks:
            out[f"{prefix}_{field}_prev_inv{k}"] = np.full(n, np.nan, dtype=np.float32)
            out[f"{prefix}_{field}_next_inv{k}"] = np.full(n, np.nan, dtype=np.float32)

    vals_by_field = {field: dep[field].to_numpy(np.float64) for field in time_fields}

    for _, idx in dep.groupby(group_cols, sort=False, observed=True).groups.items():
        idx = np.fromiter(idx, dtype=np.int64)
        if len(idx) == 0:
            continue
        ord_idx = idx[np.argsort(t[idx], kind="mergesort")]
        m = len(ord_idx)
        pos = np.arange(m)
        out.loc[ord_idx, f"{prefix}_group_n"] = m
        out.loc[ord_idx, f"{prefix}_takeoff_rank_frac"] = (pos / max(m - 1, 1)).astype(np.float32)
        gaps = np.diff(t[ord_idx])
        if m > 1:
            out.loc[ord_idx[1:], f"{prefix}_gap_prev"] = gaps.astype(np.float32)
            out.loc[ord_idx[:-1], f"{prefix}_gap_next"] = gaps.astype(np.float32)

        for field, all_vals in vals_by_field.items():
            x = all_vals[ord_idx]
            ok = np.isfinite(x)
            if ok.sum() < 2:
                continue
            ranks = np.full(m, np.nan, dtype=np.float32)
            ok_pos = np.flatnonzero(ok)
            sorted_ok_pos = ok_pos[np.argsort(x[ok], kind="mergesort")]
            ranks[sorted_ok_pos] = np.arange(len(sorted_ok_pos), dtype=np.float32)
            diff = ranks - pos
            out.loc[ord_idx, f"{prefix}_{field}_rank_minus_tko"] = diff.astype(np.float32)
            out.loc[ord_idx, f"{prefix}_{field}_rank_abs"] = np.abs(diff).astype(np.float32)

            for k in local_ks:
                prev_inv = np.full(m, np.nan, dtype=np.float32)
                next_inv = np.full(m, np.nan, dtype=np.float32)
                for i in range(m):
                    if not np.isfinite(x[i]):
                        continue
                    lo = max(0, i - k)
                    hi = min(m, i + k + 1)
                    prev_vals = x[lo:i]
                    next_vals = x[i + 1 : hi]
                    prev_inv[i] = np.sum(prev_vals > x[i]) if len(prev_vals) else 0
                    next_inv[i] = np.sum(next_vals < x[i]) if len(next_vals) else 0
                out.loc[ord_idx, f"{prefix}_{field}_prev_inv{k}"] = prev_inv
                out.loc[ord_idx, f"{prefix}_{field}_next_inv{k}"] = next_inv

    cols = list(out.columns)
    return out.reset_index(drop=True), cols


def add_frequency_features(dep: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    log("building full-sample categorical frequency features")
    out = pd.DataFrame(index=dep.index)
    for col in cols:
        vc = dep.groupby(["apt", col], observed=True)["MVT_ID"].transform("count")
        out[f"freq_apt_{col}"] = vc.astype("int32")
    return out.reset_index(drop=True), list(out.columns)


def add_same_stand_gap_features(dep: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Cheap same-stand takeoff spacing features.

    The earlier local inversion version was too slow because there are many
    tiny stand groups. These gaps keep the most direct apron-pressure signal.
    """
    log("building vectorized same-stand gap features")
    out = pd.DataFrame(index=dep.index)
    stand_key = as_str(dep["STAND"])
    tmp = dep[["apt", "day", "MVT_ID"]].copy()
    tmp["STAND_KEY"] = stand_key
    out["stand_group_n"] = tmp.groupby(["apt", "day", "STAND_KEY"], observed=True)["MVT_ID"].transform("count").astype("int16")
    s = dep[["apt", "day", "mvt_sec"]].copy()
    s["STAND_KEY"] = stand_key
    s["_idx"] = np.arange(len(dep))
    s = s.sort_values(["apt", "day", "STAND_KEY", "mvt_sec"], kind="mergesort")
    prev_t = s.groupby(["apt", "day", "STAND_KEY"], observed=True)["mvt_sec"].shift(1)
    next_t = s.groupby(["apt", "day", "STAND_KEY"], observed=True)["mvt_sec"].shift(-1)
    gap_prev = s["mvt_sec"] - prev_t
    gap_next = next_t - s["mvt_sec"]
    out["stand_gap_prev"] = np.nan
    out["stand_gap_next"] = np.nan
    out.iloc[s["_idx"].to_numpy(), out.columns.get_loc("stand_gap_prev")] = gap_prev.to_numpy(dtype=np.float32)
    out.iloc[s["_idx"].to_numpy(), out.columns.get_loc("stand_gap_next")] = gap_next.to_numpy(dtype=np.float32)
    return out.reset_index(drop=True), list(out.columns)


def nearest_arrival_features(dep: pd.DataFrame, arr: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    log("building nearest-arrival and turn features")
    out = pd.DataFrame(index=dep.index)
    n = len(dep)
    for col, dtype in [
        ("prev_arr_gap_same_stand", "float32"),
        ("next_arr_gap_same_stand", "float32"),
        ("prev_arr_taxi_same_stand", "float32"),
        ("next_arr_taxi_same_stand", "float32"),
        ("prev_arr_same_op", "float32"),
        ("prev_arr_same_type", "float32"),
    ]:
        out[col] = np.full(n, np.nan, dtype=dtype)

    dep_t = dep["mvt_sec"].to_numpy(np.float64)
    arr = arr.copy()
    arr["apt"] = arr["ADES"]
    arr["arr_sec"] = sec(arr["BLOCK_TIME_UTC"])
    arr["day"] = arr["BLOCK_TIME_UTC"].dt.date.astype(str)
    arr["arr_taxi"] = pd.to_numeric(arr["TAXITIME_SEC"], errors="coerce").astype("float32")
    arr["op"] = as_str(arr["AIRCRAFT_OPERATOR_f"])
    arr["atype"] = as_str(arr["AIRCRAFT_TYPE"])
    arr["STAND_KEY"] = as_str(arr["STAND"])
    dep_stand_key = as_str(dep["STAND"])
    arr_stand_groups = {
        key: grp.sort_values("arr_sec", kind="mergesort")
        for key, grp in arr[arr["arr_sec"].notna()].groupby(["apt", "STAND_KEY"], sort=False, observed=True)
    }

    dep_stand_tmp = dep[["apt"]].copy()
    dep_stand_tmp["STAND_KEY"] = dep_stand_key
    for key, dep_idx in dep_stand_tmp.groupby(["apt", "STAND_KEY"], sort=False, observed=True).groups.items():
        dep_idx = np.fromiter(dep_idx, dtype=np.int64)
        a = arr_stand_groups.get(key)
        if a is None or a.empty:
            continue
        at = a["arr_sec"].to_numpy(np.float64)
        pos = np.searchsorted(at, dep_t[dep_idx], side="right")
        prev = pos - 1
        next_ = pos

        valid_prev = prev >= 0
        if valid_prev.any():
            rows = dep_idx[valid_prev]
            arr_prev = a.iloc[prev[valid_prev]]
            out.loc[rows, "prev_arr_gap_same_stand"] = (dep_t[rows] - arr_prev["arr_sec"].to_numpy()).astype("float32")
            out.loc[rows, "prev_arr_taxi_same_stand"] = arr_prev["arr_taxi"].to_numpy(dtype=np.float32)
            out.loc[rows, "prev_arr_same_op"] = (
                as_str(dep.loc[rows, "AIRCRAFT_OPERATOR_f"]).to_numpy() == arr_prev["op"].to_numpy()
            ).astype("float32")
            out.loc[rows, "prev_arr_same_type"] = (
                as_str(dep.loc[rows, "AIRCRAFT_TYPE"]).to_numpy() == arr_prev["atype"].to_numpy()
            ).astype("float32")
        valid_next = next_ < len(a)
        if valid_next.any():
            rows = dep_idx[valid_next]
            arr_next = a.iloc[next_[valid_next]]
            out.loc[rows, "next_arr_gap_same_stand"] = (arr_next["arr_sec"].to_numpy() - dep_t[rows]).astype("float32")
            out.loc[rows, "next_arr_taxi_same_stand"] = arr_next["arr_taxi"].to_numpy(dtype=np.float32)

    # Arrival pressure by airport/day/stand-area using in-block time. Means use taxi-in only.
    arr_area = stand_area_features(arr["STAND"])
    arr = pd.concat([arr.reset_index(drop=True), arr_area.reset_index(drop=True)], axis=1)
    dep_area = dep[["apt", "day", "stand_area1", "mvt_sec"]].copy()
    area_arrays: dict[str, np.ndarray] = {}
    for w in [30, 60, 120]:
        area_arrays[f"arr_area_cnt_pm{w}m"] = np.zeros(n, dtype=np.int16)
        area_arrays[f"arr_area_taxi_mean_pm{w}m"] = np.full(n, np.nan, dtype=np.float32)

    arr_groups = dict(tuple(arr[arr["arr_sec"].notna()].groupby(["apt", "day", "stand_area1"], sort=False, observed=True)))
    for key, dep_idx in dep_area.groupby(["apt", "day", "stand_area1"], sort=False, observed=True).groups.items():
        a = arr_groups.get(key)
        if a is None or a.empty:
            continue
        dep_idx = np.fromiter(dep_idx, dtype=np.int64)
        a = a.sort_values("arr_sec", kind="mergesort")
        at = a["arr_sec"].to_numpy(np.float64)
        taxi = a["arr_taxi"].to_numpy(np.float64)
        taxi_nonan = np.where(np.isfinite(taxi), taxi, 0.0)
        cum_sum = np.r_[0.0, np.cumsum(taxi_nonan)]
        cum_cnt = np.r_[0, np.cumsum(np.isfinite(taxi).astype(np.int32))]
        dt = dep_t[dep_idx]
        for w in [30, 60, 120]:
            lo = np.searchsorted(at, dt - w * 60.0, side="left")
            hi = np.searchsorted(at, dt + w * 60.0, side="right")
            cnt = hi - lo
            taxi_cnt = cum_cnt[hi] - cum_cnt[lo]
            taxi_sum = cum_sum[hi] - cum_sum[lo]
            area_arrays[f"arr_area_cnt_pm{w}m"][dep_idx] = cnt.astype(np.int16)
            mean = np.divide(taxi_sum, taxi_cnt, out=np.full_like(taxi_sum, np.nan, dtype=np.float64), where=taxi_cnt > 0)
            area_arrays[f"arr_area_taxi_mean_pm{w}m"][dep_idx] = mean.astype(np.float32)

    for col, vals in area_arrays.items():
        out[col] = vals

    return out.reset_index(drop=True), list(out.columns)


def build_features() -> tuple[pd.DataFrame, dict[str, list[str]], dict[str, str]]:
    log("reading movements")
    df = pd.read_parquet(ALL_PATH, columns=MOVEMENT_COLS)
    for col in ["MVT_TIME_UTC", "BLOCK_TIME_UTC", *TIME_COLS]:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    dep = df[(df["PHASE"].eq("DEP")) & (df["ADEP"].isin(AIRPORTS))].copy()
    arr = df[(df["PHASE"].eq("ARR")) & (df["ADES"].isin(AIRPORTS))].copy()
    del df
    gc.collect()

    dep = dep.reset_index(drop=True)
    dep["apt"] = dep["ADEP"]
    dep["day"] = dep["MVT_TIME_UTC"].dt.date.astype(str)
    dep["mvt_sec"] = sec(dep["MVT_TIME_UTC"]).astype("float64")
    for col in TIME_COLS:
        safe = col.lower().replace("_time_utc", "").replace("_f", "")
        dep[f"{safe}_sec"] = sec(dep[col]).astype("float64")

    stand_parts = stand_area_features(dep["STAND"])
    dep = pd.concat([dep, stand_parts], axis=1)

    feature_blocks: dict[str, list[str]] = {}
    cat_cols: set[str] = set()
    pieces = [dep[["MVT_ID", "apt", "day", "split"]].copy()]

    time_feats, time_cols, time_cats = add_time_features(dep)
    pieces.append(time_feats.drop(columns=["MVT_ID", "apt", "day", "split"]))
    feature_blocks["time_nm"] = time_cols + time_cats
    cat_cols.update(time_cats)

    runway_order, runway_cols = add_order_features(
        dep,
        ["apt", "day", "RUNWAY"],
        ["sched_sec", "lobt_sec", "iobt_sec", "eobt_1_sec", "aobt_3_sec"],
        "rw",
    )
    rw_counts, rw_count_cols = add_group_window_counts(dep, ["apt", "day", "RUNWAY"], "mvt_sec", "rw", [5, 10, 15, 30])
    pieces += [runway_order, rw_counts]
    feature_blocks["runway_order_queue"] = runway_cols + rw_count_cols

    stand_gaps, stand_gap_cols = add_same_stand_gap_features(dep)
    stand_counts, stand_count_cols = add_group_window_counts(dep, ["apt", "day", "STAND"], "mvt_sec", "stand", [30, 60, 120])
    area_counts, area_count_cols = add_group_window_counts(dep, ["apt", "day", "stand_area1"], "mvt_sec", "area1", [15, 30, 60])
    pieces += [stand_gaps, stand_counts, area_counts]
    feature_blocks["stand_apron_pressure"] = stand_gap_cols + stand_count_cols + area_count_cols

    arr_feats, arr_cols = nearest_arrival_features(dep, arr)
    pieces.append(arr_feats)
    feature_blocks["arrival_turn"] = arr_cols
    del arr
    gc.collect()

    log("building categorical interaction features")
    cat_df = pd.DataFrame(
        {
            "RUNWAY": as_str(dep["RUNWAY"]),
            "STAND": as_str(dep["STAND"]),
            "stand_alpha": as_str(dep["stand_alpha"]),
            "stand_area1": as_str(dep["stand_area1"]),
            "stand_area2": as_str(dep["stand_area2"]),
            "AIRCRAFT_TYPE": as_str(dep["AIRCRAFT_TYPE"]),
            "AIRCRAFT_TYPE_f": as_str(dep["AIRCRAFT_TYPE_f"]),
            "AIRCRAFT_OPERATOR_f": as_str(dep["AIRCRAFT_OPERATOR_f"]),
            "ADES": as_str(dep["ADES"]),
            "MARKET_SEGMENT_f": as_str(dep["MARKET_SEGMENT_f"]),
            "FLIGHT_TYPE_f": as_str(dep["FLIGHT_TYPE_f"]),
            "WK_TBL_CAT_f": as_str(dep["WK_TBL_CAT_f"]),
        }
    )
    cat_df["stand_area1_runway"] = cat_df["stand_area1"] + "|" + cat_df["RUNWAY"]
    cat_df["type_stand_area1"] = cat_df["AIRCRAFT_TYPE"] + "|" + cat_df["stand_area1"]
    cat_df["dest_runway"] = cat_df["ADES"] + "|" + cat_df["RUNWAY"]
    cat_df["op_dest"] = cat_df["AIRCRAFT_OPERATOR_f"] + "|" + cat_df["ADES"]
    freq_df, freq_cols = add_frequency_features(
        pd.concat([dep[["MVT_ID", "apt"]].reset_index(drop=True), cat_df.reset_index(drop=True)], axis=1),
        ["RUNWAY", "STAND", "stand_area1", "AIRCRAFT_TYPE", "AIRCRAFT_OPERATOR_f", "ADES", "stand_area1_runway", "type_stand_area1"],
    )
    pieces += [cat_df.reset_index(drop=True), freq_df]
    cat_feature_cols = list(cat_df.columns)
    feature_blocks["categorical_interactions"] = cat_feature_cols + freq_cols
    cat_cols.update(cat_feature_cols)

    log("reading ADS-B feature subset")
    adsb = pd.read_parquet(ADSB_PATH, columns=ADSB_COLS)
    for c in ADSB_COLS:
        if c == "MVT_ID":
            continue
        if c == "match_cs":
            adsb[c] = adsb[c].astype("string").fillna("__NA__").astype(str)
        else:
            adsb[c] = pd.to_numeric(adsb[c], errors="coerce").astype("float32")
    adsb = adsb.rename(columns={c: f"adsb_{c}" for c in adsb.columns if c != "MVT_ID"})
    base_ids = dep[["MVT_ID"]].copy()
    adsb_merge = base_ids.merge(adsb, on="MVT_ID", how="left").drop(columns=["MVT_ID"])
    adsb_merge["adsb_has_any"] = adsb_merge[[c for c in adsb_merge.columns if c != "adsb_match_cs"]].notna().any(axis=1).astype("int8")
    pieces.append(adsb_merge)
    adsb_cols = list(adsb_merge.columns)
    feature_blocks["adsb_raw"] = adsb_cols
    cat_cols.add("adsb_match_cs")
    del adsb
    gc.collect()

    features = pd.concat([p.reset_index(drop=True) for p in pieces], axis=1)
    # Remove any accidental duplicate columns from the feature assembly.
    features = features.loc[:, ~features.columns.duplicated()]
    for c in cat_cols:
        if c in features.columns:
            features[c] = features[c].astype("category")

    combo_no_adsb = (
        feature_blocks["time_nm"]
        + feature_blocks["runway_order_queue"]
        + feature_blocks["stand_apron_pressure"]
        + feature_blocks["arrival_turn"]
        + feature_blocks["categorical_interactions"]
    )
    feature_blocks["all_no_adsb"] = combo_no_adsb
    feature_blocks["all_candidate"] = combo_no_adsb + feature_blocks["adsb_raw"]

    cat_map = {c: "category" for c in cat_cols if c in features.columns}
    return features, feature_blocks, cat_map


def metric_rows(y: np.ndarray, pred: np.ndarray, apt: pd.Series) -> list[dict[str, object]]:
    rows = []
    for a in PRIORITY_AIRPORTS:
        mask = apt.to_numpy() == a
        if not mask.any():
            continue
        mse = float(np.mean((y[mask] - pred[mask]) ** 2))
        rows.append({"airport": a, "rows": int(mask.sum()), "mse": mse, "rmse": math.sqrt(mse)})
    return rows


def fit_oof_residual(
    data: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
    n_splits: int,
    seed: int,
) -> np.ndarray:
    groups = data["day"].astype(str)
    y_resid = np.clip(data["y"].to_numpy(np.float32) - data["P"].to_numpy(np.float32), -1800.0, 1800.0)
    oof = np.zeros(len(data), dtype=np.float32)
    splitter = GroupKFold(n_splits=n_splits)
    X = data[feature_cols].copy()
    for c in cat_cols:
        if c in X.columns:
            X[c] = X[c].astype("category")

    for fold, (tr, va) in enumerate(splitter.split(X, y_resid, groups=groups), start=1):
        model = LGBMRegressor(
            objective="regression",
            n_estimators=420,
            learning_rate=0.035,
            num_leaves=31,
            min_child_samples=160,
            subsample=0.86,
            subsample_freq=1,
            colsample_bytree=0.86,
            reg_alpha=0.05,
            reg_lambda=1.5,
            random_state=seed + fold,
            n_jobs=6,
            verbose=-1,
        )
        model.fit(
            X.iloc[tr],
            y_resid[tr],
            categorical_feature=[c for c in cat_cols if c in X.columns],
        )
        oof[va] = model.predict(X.iloc[va]).astype(np.float32)
    return oof


def evaluate(features: pd.DataFrame, feature_blocks: dict[str, list[str]], cat_map: dict[str, str], outdir: Path, n_splits: int) -> pd.DataFrame:
    log("reading validation blend and joining features")
    val = pd.read_parquet(VAL_PATH)
    val["day"] = val["day"].astype(str)
    val = val[val["y"].le(7200)].copy()
    data = val.merge(features, on="MVT_ID", how="left", suffixes=("", "_feat"))
    if "apt_feat" in data.columns:
        data = data.drop(columns=["apt_feat", "day_feat"])
    data["apt"] = data["apt"].astype("category")
    if data["split"].isna().any():
        raise RuntimeError("Some validation rows did not match generated features")

    baseline_pred = data["P"].to_numpy(np.float32)
    y = data["y"].to_numpy(np.float32)
    base_by_apt = {r["airport"]: r for r in metric_rows(y, baseline_pred, data["apt"].astype(str))}
    base_mse_all = float(np.mean((y - baseline_pred) ** 2))
    log(f"ordinary validation rows={len(data):,}; baseline MSE={base_mse_all:.2f}, RMSE={math.sqrt(base_mse_all):.3f}")

    experiments = {
        "control_p_apt": [],
        "time_nm": feature_blocks["time_nm"],
        "runway_order_queue": feature_blocks["runway_order_queue"],
        "stand_apron_pressure": feature_blocks["stand_apron_pressure"],
        "arrival_turn": feature_blocks["arrival_turn"],
        "categorical_interactions": feature_blocks["categorical_interactions"],
        "adsb_raw": feature_blocks["adsb_raw"],
        "all_no_adsb": feature_blocks["all_no_adsb"],
        "all_candidate": feature_blocks["all_candidate"],
    }

    results = []
    pred_cols = {}
    control_after_by_apt: dict[str, float] = {}

    for name, block_cols in experiments.items():
        log(f"fitting experiment {name} with {len(block_cols)} candidate columns")
        feature_cols = ["P", "apt"] + [c for c in block_cols if c in data.columns]
        seen = set()
        feature_cols = [c for c in feature_cols if not (c in seen or seen.add(c))]
        cat_cols = [c for c in feature_cols if c == "apt" or c in cat_map]
        corr = fit_oof_residual(data, feature_cols, cat_cols, n_splits=n_splits, seed=20261005)
        pred = baseline_pred + corr
        pred_cols[name] = pred

        for a in PRIORITY_AIRPORTS:
            mask = data["apt"].astype(str).to_numpy() == a
            if not mask.any():
                continue
            before = float(np.mean((y[mask] - baseline_pred[mask]) ** 2))
            after = float(np.mean((y[mask] - pred[mask]) ** 2))
            if name == "control_p_apt":
                control_after_by_apt[a] = after
            vs_control = np.nan if name == "control_p_apt" else 100.0 * (control_after_by_apt.get(a, np.nan) - after) / control_after_by_apt.get(a, np.nan)
            results.append(
                {
                    "feature_set": name,
                    "airport": a,
                    "rows": int(mask.sum()),
                    "mse_before": before,
                    "rmse_before": math.sqrt(before),
                    "mse_after": after,
                    "rmse_after": math.sqrt(after),
                    "reduction_pct": 100.0 * (before - after) / before,
                    "vs_control_pct": vs_control,
                    "n_features": len(feature_cols),
                }
            )
        # Persist OOF predictions for later diagnosis.
        np.save(outdir / f"oof_{name}.npy", pred)

    res = pd.DataFrame(results)
    res.to_csv(outdir / "scores_by_airport.csv", index=False)
    data[["MVT_ID", "day", "apt", "y", "P", "ev"]].to_parquet(outdir / "validation_rows_used.parquet", index=False)

    winners = (
        res[res["feature_set"].ne("control_p_apt")]
        .replace([np.inf, -np.inf], np.nan)
        .dropna(subset=["vs_control_pct"])
    )
    save_sets = sorted(winners.loc[winners["vs_control_pct"].gt(2.0), "feature_set"].unique())
    for name in save_sets:
        cols = ["MVT_ID"] + [c for c in feature_blocks[name] if c in features.columns]
        path = outdir / f"feature_table_{name}.parquet"
        log(f"saving >2% vs-control feature table {path.name} with {len(cols)-1} features")
        features.loc[:, cols].to_parquet(path, index=False)

    with open(outdir / "feature_blocks.json", "w") as f:
        json.dump({k: v for k, v in feature_blocks.items()}, f, indent=2)
    return res


def write_report(res: pd.DataFrame, outdir: Path, n_splits: int) -> None:
    log("writing REPORT.md")
    show_sets = [
        "control_p_apt",
        "time_nm",
        "runway_order_queue",
        "stand_apron_pressure",
        "arrival_turn",
        "categorical_interactions",
        "adsb_raw",
        "all_no_adsb",
        "all_candidate",
    ]
    lines = []
    lines.append("# Residual Feature Research Report\n")
    lines.append(f"Scope: Jan+Jul 2025 departures with `y <= 7200`, evaluated by day-grouped GroupKFold residual LightGBM with K={n_splits}. Target residual was clipped to +/-1800 seconds. Features were label-free for departures; arrival in-block/taxi-in fields were used only in the arrival-turn block.\n")
    lines.append("Baseline `before` is the supplied current-best prediction `P`. `control_p_apt` is the required residual model using only `P + airport`. `% reduction` is vs the uncorrected `P`; `vs control` is vs `control_p_apt`.\n")

    lines.append("## Findings Table\n")
    lines.append("| feature set | airport | rows | MSE before | MSE after | % reduction | vs control | notes |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    notes = {
        "control_p_apt": "calibration/control only",
        "time_nm": "takeoff minus schedule/NM times; missing flags; LTFM AOBT plateau flag",
        "runway_order_queue": "takeoff gaps/counts and order inversions within airport-day-runway",
        "stand_apron_pressure": "same-stand gaps/counts and stand-area departure pressure",
        "arrival_turn": "nearest same-stand arrivals and stand-area arrival pressure",
        "categorical_interactions": "stand/runway/type/operator/route interactions and frequencies",
        "adsb_raw": "raw ADS-B ground evidence columns only",
        "all_no_adsb": "all non-ADS-B candidate blocks",
        "all_candidate": "all candidate blocks including ADS-B",
    }
    top_airports = ["LTFM", "LFPG", "EGLL", "LEBL", "LEMD", "EDDF", "EDDM", "EHAM", "LIRF", "LSZH"]
    for fs in show_sets:
        sub = res[(res["feature_set"].eq(fs)) & (res["airport"].isin(top_airports))].copy()
        for _, r in sub.iterrows():
            vs = "" if pd.isna(r["vs_control_pct"]) else f"{r['vs_control_pct']:.2f}%"
            lines.append(
                f"| {fs} | {r['airport']} | {int(r['rows'])} | {r['mse_before']:.1f} | "
                f"{r['mse_after']:.1f} | {r['reduction_pct']:.2f}% | {vs} | {notes.get(fs, '')} |"
            )

    best = (
        res[res["feature_set"].ne("control_p_apt")]
        .sort_values(["vs_control_pct", "reduction_pct"], ascending=False)
        .head(12)
    )
    lines.append("\n## Top Positive Results vs Control\n")
    lines.append("| feature set | airport | MSE after | vs control | % reduction vs P |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, r in best.iterrows():
        lines.append(
            f"| {r['feature_set']} | {r['airport']} | {r['mse_after']:.1f} | "
            f"{r['vs_control_pct']:.2f}% | {r['reduction_pct']:.2f}% |"
        )

    bad = res[(res["feature_set"].ne("control_p_apt")) & (res["vs_control_pct"].lt(0))]
    lines.append("\n## What Did Not Work\n")
    if bad.empty:
        lines.append("No candidate block was worse than the `P + airport` control for every airport, but many gains are small and should be treated as exploratory until retrained against the production stack.\n")
    else:
        worst = bad.sort_values("vs_control_pct").head(12)
        lines.append("Several candidate/airport pairs were worse than the calibration control, so they should not be blindly added as global corrections:\n")
        lines.append("| feature set | airport | vs control | note |")
        lines.append("|---|---:|---:|---|")
        for _, r in worst.iterrows():
            lines.append(f"| {r['feature_set']} | {r['airport']} | {r['vs_control_pct']:.2f}% | OOF residual correction increased MSE |")

    saved = sorted(p.name for p in outdir.glob("feature_table_*.parquet"))
    lines.append("\n## Artifacts\n")
    lines.append("- `residual_feature_research.py`: full reproducible local script.")
    lines.append("- `scores_by_airport.csv`: detailed score table.")
    lines.append("- `validation_rows_used.parquet`: ordinary validation row IDs and supplied predictions.")
    lines.append("- `feature_blocks.json`: columns in each feature block.")
    if saved:
        lines.append("- Saved feature tables for feature sets with at least one airport >2% better than control: " + ", ".join(f"`{s}`" for s in saved) + ".")
    else:
        lines.append("- No feature set exceeded +2% vs control at any airport, so no all-year feature table was saved.")
    lines.append("\n## Caveats\n")
    lines.append("- This is residual research on the supplied Jan+Jul 2025 OOF blend, not a leaderboard submission.")
    lines.append("- Features use takeoff-time context and arrival in-block/taxi-in data as allowed by the prompt, but no departure label is used in feature construction.")
    lines.append("- Some candidate blocks overlap information already used by the current best system; gains here indicate residual exploitable signal or calibration, not necessarily entirely novel production lift.")

    (outdir / "REPORT.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("."))
    parser.add_argument("--splits", type=int, default=8)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    features, blocks, cat_map = build_features()
    log(f"feature matrix rows={len(features):,}, cols={features.shape[1]:,}")
    res = evaluate(features, blocks, cat_map, args.outdir, n_splits=args.splits)
    write_report(res, args.outdir, args.splits)
    log("done")


if __name__ == "__main__":
    main()

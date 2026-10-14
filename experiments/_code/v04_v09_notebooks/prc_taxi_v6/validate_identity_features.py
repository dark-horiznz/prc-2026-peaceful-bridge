#!/usr/bin/env python3
"""Matched V5-versus-identity-feature ablation for PRC taxi-out residuals.

The executed V5 notebook is the feature-source of truth.  This script adds only
label-free fields that V5 read but discarded (full flight/callsign and the NM
route consistency fields), then evaluates them with the same CatBoost settings.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_NOTEBOOK = ROOT / "prc_taxi_v6/PRC_2026_Taxi_Out_Submission_v5_executed.ipynb"
DEFAULT_DATA = Path("<scratch>")
EXCLUDED_SURFACE = [
    "surface_active_at_takeoff",
    "surface_active_at_offblock",
    "queue_change_during_proxy",
]
IDENTITY_RAW_COLUMNS = ["ADEP_flt", "ADES_flt", "ADES_FILED_flt"]


def load_v5_feature_namespace(path: Path) -> dict:
    notebook = json.loads(path.read_text())
    namespace = {"np": np, "pd": pd, "Path": Path, "re": re}
    exec("".join(notebook["cells"][6]["source"]), namespace)
    return namespace


def safe_text(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("__NA__")


def add_identity_features(raw: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    dep = raw.loc[safe_text(raw["PHASE_mvt"]).eq("DEP")].reset_index(drop=True)
    out = X.copy()
    out["flight_full"] = safe_text(dep["FLIGHT_mvt"])
    out["callsign_full"] = safe_text(dep["CALLSIGN_flt"])
    out["nm_adep"] = safe_text(dep["ADEP_flt"])
    out["nm_ades"] = safe_text(dep["ADES_flt"])
    out["nm_ades_filed"] = safe_text(dep["ADES_FILED_flt"])
    out["nm_route"] = out["nm_adep"] + "|" + out["nm_ades"]
    out["airport_flight"] = safe_text(dep["ADEP_mvt"]) + "|" + out["flight_full"]
    out["airport_callsign"] = safe_text(dep["ADEP_mvt"]) + "|" + out["callsign_full"]
    out["adep_match"] = (safe_text(dep["ADEP_mvt"]) == out["nm_adep"]).astype("int8")
    out["ades_match"] = (safe_text(dep["ADES_mvt"]) == out["nm_ades"]).astype("int8")
    out["filed_ades_match"] = (out["nm_ades"] == out["nm_ades_filed"]).astype("int8")
    return out


def add_timestamp_precision_features(raw: pd.DataFrame, X: pd.DataFrame, datetime_cols: list[str]) -> pd.DataFrame:
    dep = raw.loc[safe_text(raw["PHASE_mvt"]).eq("DEP")].reset_index(drop=True)
    out = X.copy()
    for col in datetime_cols:
        timestamp = pd.to_datetime(dep[col], utc=True, errors="coerce")
        short = col.removesuffix("_flt").removesuffix("_mvt").lower()
        out[f"{short}_second"] = timestamp.dt.second.astype("float32")
        out[f"{short}_minute"] = timestamp.dt.minute.astype("float32")
        out[f"{short}_rounded_minute"] = timestamp.dt.second.eq(0).astype("int8")
    return out


def add_arrival_taxi_features(raw: pd.DataFrame, X: pd.DataFrame, target: str) -> pd.DataFrame:
    """Use the observable arrival taxi-in labels as contemporaneous state."""
    phase = safe_text(raw["PHASE_mvt"]).to_numpy()
    dep = raw.loc[phase == "DEP"].reset_index(drop=True)
    arr = raw.loc[phase == "ARR"].reset_index(drop=True)
    out = X.copy()
    dep_time = pd.to_datetime(dep["MVT_TIME_UTC_mvt"], utc=True).astype("int64").to_numpy()
    dep_airport = safe_text(dep["ADEP_mvt"]).to_numpy()
    arr_time_all = pd.to_datetime(arr["MVT_TIME_UTC_mvt"], utc=True).astype("int64").to_numpy()
    arr_airport_all = safe_text(arr["ADES_mvt"]).to_numpy()
    arr_target_all = pd.to_numeric(arr[target], errors="coerce").to_numpy("float64")

    for minutes in (15, 30, 60, 120):
        for suffix in ("past_mean", "symmetric_mean", "symmetric_std"):
            out[f"arrival_taxi_{minutes}m_{suffix}"] = np.full(len(dep), np.nan, "float32")

    for airport in np.unique(dep_airport):
        dep_idx = np.flatnonzero(dep_airport == airport)
        arr_mask = (arr_airport_all == airport) & np.isfinite(arr_target_all)
        order = np.argsort(arr_time_all[arr_mask], kind="stable")
        times = arr_time_all[arr_mask][order]
        # Robust clipping prevents the few arrival timestamp corruptions from
        # polluting an entire local window while retaining real congestion.
        values = np.clip(arr_target_all[arr_mask][order], 0, 3600)
        prefix = np.r_[0.0, np.cumsum(values)]
        prefix2 = np.r_[0.0, np.cumsum(values * values)]
        queries = dep_time[dep_idx]
        for minutes in (15, 30, 60, 120):
            width = minutes * 60 * 10**9
            past_left = np.searchsorted(times, queries - width, side="left")
            center = np.searchsorted(times, queries, side="left")
            sym_left = past_left
            sym_right = np.searchsorted(times, queries + width, side="right")

            past_n = center - past_left
            past_sum = prefix[center] - prefix[past_left]
            past_mean = np.divide(past_sum, past_n, out=np.full(len(dep_idx), np.nan), where=past_n > 0)

            sym_n = sym_right - sym_left
            sym_sum = prefix[sym_right] - prefix[sym_left]
            sym_sum2 = prefix2[sym_right] - prefix2[sym_left]
            sym_mean = np.divide(sym_sum, sym_n, out=np.full(len(dep_idx), np.nan), where=sym_n > 0)
            sym_var = np.divide(sym_sum2, sym_n, out=np.full(len(dep_idx), np.nan), where=sym_n > 0) - sym_mean**2
            out.loc[dep_idx, f"arrival_taxi_{minutes}m_past_mean"] = past_mean.astype("float32")
            out.loc[dep_idx, f"arrival_taxi_{minutes}m_symmetric_mean"] = sym_mean.astype("float32")
            out.loc[dep_idx, f"arrival_taxi_{minutes}m_symmetric_std"] = np.sqrt(np.maximum(sym_var, 0)).astype("float32")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--holdout", type=int, choices=(1, 7), required=True)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--depth", type=int, default=9)
    parser.add_argument("--sample", type=int, default=600_000)
    parser.add_argument("--season-radius", type=int, default=2, choices=range(0, 7))
    parser.add_argument("--only", choices=("v5", "identity", "precision", "arrival_labels", "both"), default="both")
    parser.add_argument("--specialists", action="store_true")
    parser.add_argument("--specialist-iterations", type=int, default=500)
    args = parser.parse_args()

    ns = load_v5_feature_namespace(args.notebook)
    read_cols = list(dict.fromkeys(ns["READ_COLS"] + IDENTITY_RAW_COLUMNS))
    frames: dict[str, list[pd.DataFrame]] = {"v5": [], "identity": [], "precision": [], "arrival_labels": []}
    metas, months, flight_ids = [], [], []
    for path in sorted(args.data.glob("training_*.parquet")):
        raw = pd.read_parquet(path, columns=read_cols)
        month = ns["month_from_path"](path)
        meta, base = ns["make_features"](raw, month)
        v5 = ns["add_surface_features"](raw, meta, base).drop(columns=EXCLUDED_SURFACE)
        frames["v5"].append(v5)
        frames["identity"].append(add_identity_features(raw, v5))
        frames["precision"].append(add_timestamp_precision_features(raw, v5, ns["DATETIME_COLS"]))
        frames["arrival_labels"].append(add_arrival_taxi_features(raw, v5, ns["TARGET"]))
        metas.append(meta)
        months.append(np.full(len(meta), month, dtype="int8"))
        flight_ids.append(
            raw.loc[raw["PHASE_mvt"].astype("string").fillna("__NA__").eq("DEP"), "FLIGHT_ID_mvt"]
            .reset_index(drop=True)
            .to_numpy()
        )
        print(path.name, len(meta), flush=True)

    meta = pd.concat(metas, ignore_index=True)
    month = np.concatenate(months)
    flight_id = np.concatenate(flight_ids)
    y = meta[ns["TARGET"]].to_numpy("float32")
    proxy = pd.concat(frames["v5"], ignore_index=True)["mvt_minus_AOBT_3_flt"].to_numpy("float32")
    residual = y - proxy
    cyclic_distance = np.minimum((month - args.holdout) % 12, (args.holdout - month) % 12)
    fit = (
        (month != args.holdout)
        & (cyclic_distance <= args.season_radius)
        & np.isfinite(proxy)
        & np.isfinite(residual)
        & (np.abs(residual) <= 7200)
    )
    valid = (month == args.holdout) & np.isfinite(proxy)
    fit_idx = np.flatnonzero(fit)
    if 0 < args.sample < len(fit_idx):
        fit_idx = np.random.default_rng(2026).choice(fit_idx, args.sample, replace=False)
    valid_idx = np.flatnonzero(valid)

    labels = [args.only] if args.only != "both" else ["v5", "identity"]
    for label in labels:
        frame = pd.concat(frames[label], ignore_index=True)
        cats = [c for c in frame if not pd.api.types.is_numeric_dtype(frame[c])]
        for col in cats:
            frame[col] = frame[col].astype("string").fillna("__NA__").astype(str)
        model = CatBoostRegressor(
            loss_function="RMSE",
            iterations=args.iterations,
            depth=args.depth,
            learning_rate=0.07,
            l2_leaf_reg=8,
            random_seed=2026,
            bootstrap_type="Bayesian",
            bagging_temperature=0.7,
            random_strength=0.3,
            max_ctr_complexity=1,
            one_hot_max_size=32,
            allow_writing_files=False,
            verbose=100,
            thread_count=-1,
        )
        model.fit(Pool(frame.iloc[fit_idx], residual[fit_idx], cat_features=cats))
        prediction = model.predict(frame.iloc[valid_idx])
        error = residual[valid_idx] - prediction
        clean = y[valid_idx] <= 10_000
        result = {
            "variant": label,
            "holdout": args.holdout,
            "features": frame.shape[1],
            "categoricals": len(cats),
            "depth": args.depth,
            "fit_rows": len(fit_idx),
            "season_radius": args.season_radius,
            "valid_rows": len(valid_idx),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "clean_rmse": float(np.sqrt(np.mean(error[clean] ** 2))),
        }
        print("RESULT", json.dumps(result, sort_keys=True), flush=True)

        # Multiple departure movement records for one FLIGHT_ID describe the
        # same physical off-block event.  Enforce a common predicted block time
        # by averaging residual predictions within the flight.
        valid_flight = flight_id[valid_idx]
        grouped_prediction = (
            pd.Series(prediction)
            .groupby(valid_flight, dropna=False)
            .transform("mean")
            .to_numpy()
        )
        grouped_error = residual[valid_idx] - grouped_prediction
        duplicate = pd.Series(valid_flight).duplicated(keep=False).to_numpy()
        print(
            "RESULT",
            json.dumps(
                {
                    "variant": f"{label}+flight_consistency",
                    "holdout": args.holdout,
                    "duplicate_rows": int(duplicate.sum()),
                    "rmse": float(np.sqrt(np.mean(grouped_error**2))),
                    "clean_rmse": float(np.sqrt(np.mean(grouped_error[clean] ** 2))),
                },
                sort_keys=True,
            ),
            flush=True,
        )

        if args.specialists:
            airports = meta["ADEP_mvt"].astype(str).to_numpy()
            specialist_prediction = np.full(len(valid_idx), np.nan, dtype="float64")
            for airport in sorted(np.unique(airports[valid_idx])):
                airport_fit = fit_idx[airports[fit_idx] == airport]
                airport_valid_pos = np.flatnonzero(airports[valid_idx] == airport)
                airport_valid = valid_idx[airport_valid_pos]
                specialist = CatBoostRegressor(
                    loss_function="RMSE",
                    iterations=args.specialist_iterations,
                    depth=8,
                    learning_rate=0.07,
                    l2_leaf_reg=12,
                    random_seed=2026,
                    bootstrap_type="Bayesian",
                    bagging_temperature=0.7,
                    random_strength=0.3,
                    max_ctr_complexity=1,
                    one_hot_max_size=32,
                    allow_writing_files=False,
                    verbose=False,
                    thread_count=-1,
                )
                specialist.fit(Pool(frame.iloc[airport_fit], residual[airport_fit], cat_features=cats))
                specialist_prediction[airport_valid_pos] = specialist.predict(frame.iloc[airport_valid])
                print(
                    "SPECIALIST",
                    airport,
                    len(airport_fit),
                    len(airport_valid),
                    flush=True,
                )
            if not np.isfinite(specialist_prediction).all():
                raise RuntimeError("Specialist predictions are incomplete")
            truth = residual[valid_idx]
            candidate_weights = (0.0, 0.25, 0.5, 0.75, 1.0)
            for airport in sorted(np.unique(airports[valid_idx])):
                airport_mask = airports[valid_idx] == airport
                airport_rows = []
                for weight in candidate_weights:
                    blended = prediction * (1 - weight) + specialist_prediction * weight
                    airport_error = truth[airport_mask] - blended[airport_mask]
                    airport_rows.append((weight, float(np.sqrt(np.mean(airport_error**2)))))
                best_weight, best_rmse = min(airport_rows, key=lambda item: item[1])
                print(
                    "AIRPORT_RESULT",
                    json.dumps(
                        {
                            "airport": airport,
                            "holdout": args.holdout,
                            "global_rmse": airport_rows[0][1],
                            "best_specialist_weight": best_weight,
                            "best_rmse": best_rmse,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            for weight in (0.25, 0.5, 0.75, 1.0):
                blended = prediction * (1 - weight) + specialist_prediction * weight
                specialist_error = truth - blended
                specialist_result = {
                    "variant": f"{label}+airport_specialist",
                    "holdout": args.holdout,
                    "specialist_weight": weight,
                    "rmse": float(np.sqrt(np.mean(specialist_error**2))),
                    "clean_rmse": float(np.sqrt(np.mean(specialist_error[clean] ** 2))),
                }
                print("RESULT", json.dumps(specialist_result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

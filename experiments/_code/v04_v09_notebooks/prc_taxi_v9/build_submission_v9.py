"""Build the standalone V9 Colab notebook from the audited V8 notebook."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "PRC_2026_Taxi_Out_Submission_v8.ipynb"
OUT = ROOT / "PRC_2026_Taxi_Out_Submission_v9.ipynb"

notebook = copy.deepcopy(json.loads(SOURCE.read_text()))
cells = notebook["cells"]


def source(index):
    return "".join(cells[index]["source"])


def put(index, value):
    cells[index]["source"] = value.splitlines(True)


put(0, """# PRC 2026 — peaceful-bridge V9: conservative missing-AOBT overlay

Run all cells in Colab with a GPU and upload `prc-2026-datasets.zip` when
prompted. The notebook downloads `peaceful-bridge_v9.parquet` and a complete
audit ZIP. It needs no Drive mount, local project file, or competition credential.

V8 scored 296.0774 after its proposed timestamp classifier failed validation and
the notebook exported a stochastic V7-method retrain. V9 keeps that finite-AOBT
baseline unchanged. Its only new intervention is a season-local, uncapped
conditional-mean regression for missing-AOBT rows. It activates only when the
new prediction exceeds 3,000 seconds and blends 30% new model with 70% baseline.

January, April, July, and October are strict outer holdouts. Every label, including
the extreme tail, remains in the RMSE calculation. The overlay is enabled only if
it reduces full-fold squared error in every holdout and in the pooled result. If
the rule fails, the exported parquet is the V7-method fallback and the manifest
records the rejection. The already measured four-fold estimate was 281.254 to
278.746 pooled RMSE, with all four folds improving; this is not a guarantee of a
leaderboard gain.

Keep validation enabled on the first run. The main baseline folds and production
models use the GPU; the small missing-row ensembles use CPU for reproducibility.
""")

config = source(2)
config = config.replace("SUBMISSION_VERSION = 8", "SUBMISSION_VERSION = 9")
config = config.replace(
    "# New model is never enabled without the four-fold acceptance report.\n"
    "USE_TIMESTAMP_EXPERTS = False\n",
    """# Missing-row overlay controls frozen from the audited four-fold experiment.
MISSING_RADIUS = 2
MISSING_TREES = 700
MISSING_BLEND = 0.30
MISSING_GATE = 3000.0
MISSING_SEED_OFFSETS = (0, 2020, 4040)
APPLY_PREVALIDATED_WHEN_SKIP = True
USE_MISSING_EXPECTED = False
""",
)
assert "USE_TIMESTAMP_EXPERTS" not in config
put(2, config)

put(10, """## 4. Frozen baseline and strict seasonal evaluation

The V7 configuration remains weight 0.5, cap 7,200, and Rome threshold 14,000.
V9 does not retune it. Four complete month holdouts first reconstruct the baseline;
the candidate model is then trained only on missing-AOBT rows outside the holdout
and within a circular two-month seasonal radius. Acceptance uses uncapped targets
and exact squared error, not a tail-trimmed diagnostic.
""")

put(12, '''# Dedicated feature view and model for the rare missing-AOBT regime.
# Constant/unavailable AOBT interval columns are removed; all other supplied,
# label-free features remain available to CatBoost.
MISSING_DROP_TOKENS = (
    "AOBT_3_flt", "during_proxy", "proxy_mean", "proxy_median", "proxy_std",
)

def make_missing_frame(X, meta):
    keep = [c for c in X.columns if not any(token in c for token in MISSING_DROP_TOKENS)]
    frame = X[keep].copy()
    movement = pd.to_datetime(meta["MVT_TIME_UTC_mvt"], utc=True, errors="coerce")
    schedule = pd.to_datetime(meta["SCHED_TIME_UTC_mvt"], utc=True, errors="coerce")
    schedule_gap = (movement - schedule).dt.total_seconds().to_numpy("float64")
    frame["schedule_hour_utc"] = schedule.dt.hour.to_numpy("float32")
    frame["schedule_dow_utc"] = schedule.dt.dayofweek.to_numpy("float32")
    frame["schedule_gap_positive"] = np.maximum(schedule_gap, 0).astype("float32")
    frame["schedule_gap_abs_log1p"] = np.log1p(np.abs(schedule_gap)).astype("float32")
    frame["schedule_gap_over_7200"] = (schedule_gap > 7200).astype("int8")
    frame["schedule_gap_over_14000"] = (schedule_gap > 14000).astype("int8")
    return frame

def missing_catboost_params(seed):
    return dict(
        loss_function="RMSE", iterations=MISSING_TREES, depth=7,
        learning_rate=0.035, l2_leaf_reg=20.0, random_seed=int(seed),
        allow_writing_files=False, verbose=False, thread_count=4,
        task_type="CPU",
    )

def fit_missing_expected(X_fit, y_fit, X_query, seed):
    if len(X_fit) < 100 or len(X_query) == 0:
        raise ValueError("Insufficient missing-AOBT training or query rows")
    categories = [c for c in X_fit if not pd.api.types.is_numeric_dtype(X_fit[c])]
    predictions = []
    for offset in MISSING_SEED_OFFSETS:
        model = CatBoostRegressor(**missing_catboost_params(seed + offset))
        model.fit(Pool(X_fit, y_fit, cat_features=categories))
        predictions.append(model.predict(X_query))
        del model
        gc.collect()
    result = np.mean(np.vstack(predictions), axis=0)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite missing-AOBT prediction")
    return np.maximum(result, 60.0)

def apply_missing_overlay(baseline, missing_positions, model_prediction):
    result = np.asarray(baseline, dtype="float64").copy()
    missing_positions = np.asarray(missing_positions, dtype=int)
    model_prediction = np.asarray(model_prediction, dtype="float64")
    fire = model_prediction > MISSING_GATE
    chosen = missing_positions[fire]
    result[chosen] = (
        (1.0 - MISSING_BLEND) * result[chosen]
        + MISSING_BLEND * model_prediction[fire]
    )
    return result, fire

def strict_missing_acceptance(report):
    required = set(VALIDATION_MONTHS)
    if set(report["month"]) != required:
        return False
    each_fold = (report["candidate_sse"] < report["baseline_sse"]).all()
    pooled = report["candidate_sse"].sum() < report["baseline_sse"].sum()
    return bool(each_fold and pooled)

missing_X_train = make_missing_frame(X_train, train_meta)
missing_X_rank = make_missing_frame(X_rank, rank_meta)
assert missing_X_train.columns.equals(missing_X_rank.columns)
print("Missing-AOBT model features:", missing_X_train.shape[1])
''')

put(13, '''# Strict outer evaluation: the complete holdout month is excluded.
missing_rows, missing_segments = [], []
if RUN_VALIDATION:
    for fold in fold_cache:
        month = fold["month"]
        valid_mask = train_month == month
        valid_absolute = np.flatnonzero(valid_mask)
        missing_local = ~np.isfinite(fold["proxy"])
        missing_positions = np.flatnonzero(missing_local)
        query_absolute = valid_absolute[missing_positions]
        cyclic_distance = np.minimum(
            (train_month - month) % 12,
            (month - train_month) % 12,
        )
        fit = (
            (train_month != month)
            & (cyclic_distance <= MISSING_RADIUS)
            & ~finite_proxy_train
            & np.isfinite(y)
            & (y >= 0)
        )
        baseline, _ = apply_hybrid(
            fold["direct"], fold["residual"], fold["proxy"],
            fold["meta"], **SELECTED_CONFIG,
        )
        print(
            f"Missing-AOBT holdout {month:02d}: "
            f"train={int(fit.sum()):,}, query={len(query_absolute):,}",
            flush=True,
        )
        model_prediction = fit_missing_expected(
            missing_X_train.loc[fit], y[fit],
            missing_X_train.iloc[query_absolute], seed=SEED + month,
        )
        candidate, fire = apply_missing_overlay(
            baseline, missing_positions, model_prediction,
        )
        baseline_sse = float(np.sum((fold["y"] - baseline) ** 2))
        candidate_sse = float(np.sum((fold["y"] - candidate) ** 2))
        missing_rows.append(dict(
            month=int(month), rows=len(baseline), missing_rows=int(missing_local.sum()),
            overlay_rows=int(fire.sum()), baseline_rmse=rmse(fold["y"], baseline),
            candidate_rmse=rmse(fold["y"], candidate),
            baseline_sse=baseline_sse, candidate_sse=candidate_sse,
            sse_reduction=baseline_sse-candidate_sse,
        ))
        audit = fold["meta"][[ID_COL, "ADEP_mvt"]].copy()
        audit["target"] = fold["y"]
        audit["missing_aobt"] = missing_local
        audit["baseline"] = baseline
        audit["missing_model"] = np.nan
        audit.loc[missing_positions, "missing_model"] = model_prediction
        audit["overlay_applied"] = False
        audit.loc[missing_positions[fire], "overlay_applied"] = True
        audit["candidate"] = candidate
        audit.to_parquet(OUTPUT_DIR / f"v9_oof_{month:02d}.parquet", index=False)
        for airport in sorted(audit["ADEP_mvt"].unique()):
            for is_missing in (False, True):
                mask = (
                    audit["ADEP_mvt"].eq(airport).to_numpy()
                    & (missing_local == is_missing)
                )
                if mask.any():
                    missing_segments.append(dict(
                        month=int(month), airport=airport,
                        missing_aobt=is_missing, rows=int(mask.sum()),
                        baseline_sse=float(np.sum((fold["y"][mask]-baseline[mask])**2)),
                        candidate_sse=float(np.sum((fold["y"][mask]-candidate[mask])**2)),
                    ))
    missing_report = pd.DataFrame(missing_rows)
    missing_report["gain"] = (
        missing_report["baseline_rmse"] - missing_report["candidate_rmse"]
    )
    USE_MISSING_EXPECTED = strict_missing_acceptance(missing_report)
    display(missing_report.round(4))
    missing_report.to_csv(OUTPUT_DIR / "v9_validation.csv", index=False)
    pd.DataFrame(missing_segments).to_csv(
        OUTPUT_DIR / "v9_error_segments.csv", index=False,
    )
    for column in ["baseline_sse", "candidate_sse"]:
        pooled = np.sqrt(missing_report[column].sum() / missing_report["rows"].sum())
        print(column, "pooled RMSE:", pooled)
else:
    USE_MISSING_EXPECTED = APPLY_PREVALIDATED_WHEN_SKIP
    print(
        "Validation disabled; using the frozen prevalidated overlay setting:",
        USE_MISSING_EXPECTED,
    )
print("Missing-AOBT overlay accepted:", USE_MISSING_EXPECTED)
''')

put(14, """## 5. Fit all 2025 departures and predict January/July 2026

The production baseline uses all eligible 2025 rows. Separate missing-AOBT
ensembles are fit for January and July using the same circular seasonal window.
The final overlay is gated and blended exactly as in validation.
""")

production = source(15)
marker = "# Preserve baseline predictions for a transparent comparison, irrespective of gate."
assert marker in production
production = production[:production.index(marker)] + '''# Apply the accepted overlay only to ranking rows with missing AOBT.
v7_baseline_rank = final_pred.copy()
missing_production_rows = []
if USE_MISSING_EXPECTED:
    for target_month in RANKING_MONTHS:
        cyclic_distance = np.minimum(
            (train_month - target_month) % 12,
            (target_month - train_month) % 12,
        )
        fit = (
            (cyclic_distance <= MISSING_RADIUS)
            & ~finite_proxy_train
            & np.isfinite(y)
            & (y >= 0)
        )
        query_absolute = np.flatnonzero(
            (rank_month == target_month) & ~finite_proxy_rank
        )
        print(
            f"Production missing-AOBT month {target_month:02d}: "
            f"train={int(fit.sum()):,}, query={len(query_absolute):,}",
            flush=True,
        )
        model_prediction = fit_missing_expected(
            missing_X_train.loc[fit], y[fit],
            missing_X_rank.iloc[query_absolute], seed=SEED + target_month,
        )
        local_baseline = final_pred[query_absolute].copy()
        local_candidate, fire = apply_missing_overlay(
            local_baseline, np.arange(len(query_absolute)), model_prediction,
        )
        final_pred[query_absolute] = local_candidate
        for pos, absolute in enumerate(query_absolute):
            missing_production_rows.append(dict(
                movement_id=rank_meta.iloc[absolute][ID_COL],
                airport=rank_meta.iloc[absolute]["ADEP_mvt"],
                month=int(target_month), baseline=float(local_baseline[pos]),
                missing_model=float(model_prediction[pos]),
                overlay_applied=bool(fire[pos]), final=float(local_candidate[pos]),
            ))
missing_production_report = pd.DataFrame(missing_production_rows)
if len(missing_production_report):
    missing_production_report.to_parquet(
        OUTPUT_DIR / "v9_missing_rank_predictions.parquet", index=False,
    )
    display(
        missing_production_report.groupby(["month", "airport"], observed=True)
        .agg(rows=("final", "size"), applied=("overlay_applied", "sum"))
    )
assert np.isfinite(final_pred).all() and (final_pred >= 0).all()
print(
    "Final prediction method:",
    "missing-AOBT overlay + V7 baseline" if USE_MISSING_EXPECTED else "V7 fallback",
)
'''
put(15, production)

put(16, """## 6. Create, verify, and download the official parquet submission

Template order, exact ID coverage, schema, finiteness, and disk round-trip are
checked before download. The audit bundle includes validation and row-level
evidence; upload only the submission parquet to the competition bucket.
""")

submission_prefix = source(17).split("run_manifest = {", 1)[0]
put(17, submission_prefix + '''run_manifest = {
    "submission": submission_name,
    "missing_expected_enabled": USE_MISSING_EXPECTED,
    "missing_acceptance_rule": "strictly lower SSE in each of Jan/Apr/Jul/Oct and pooled",
    "missing_validation": missing_rows,
    "missing_radius": MISSING_RADIUS,
    "missing_trees": MISSING_TREES,
    "missing_blend": MISSING_BLEND,
    "missing_gate": MISSING_GATE,
    "missing_seed_offsets": list(MISSING_SEED_OFFSETS),
    "rows": len(check),
    "config": SELECTED_CONFIG,
    "direct_iterations": direct_iterations,
    "residual_iterations_by_month": residual_iterations_by_month,
    "residual_seeds_by_month": residual_seeds_by_month,
    "season_radius": SEASON_RADIUS,
    "residual_ensemble_size": RESIDUAL_ENSEMBLE_SIZE,
    "surface_feature_count": 16,
    "excluded_surface_features": V5_EXCLUDED_SURFACE_FEATURES,
    "rome_repairs": int(rome_repair.sum()),
    "features": X_train.columns.tolist(),
    "missing_features": missing_X_train.columns.tolist(),
}
with open(OUTPUT_DIR / "run_manifest.json", "w") as handle:
    json.dump(run_manifest, handle, indent=2)

if IN_COLAB:
    files.download(str(submission_path))

audit_zip = OUTPUT_DIR / f"{TEAM_NAME}_v{SUBMISSION_VERSION}_audit.zip"
with zipfile.ZipFile(audit_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    names = [submission_path, OUTPUT_DIR / "run_manifest.json"]
    if RUN_VALIDATION:
        names += [
            OUTPUT_DIR / "v9_validation.csv",
            OUTPUT_DIR / "v9_error_segments.csv",
        ]
        names += [
            OUTPUT_DIR / f"v9_oof_{month:02d}.parquet"
            for month in VALIDATION_MONTHS
        ]
    if USE_MISSING_EXPECTED and len(missing_production_report):
        names += [OUTPUT_DIR / "v9_missing_rank_predictions.parquet"]
    for path in names:
        archive.write(path, arcname=path.name)
print("Audit bundle:", audit_zip)
if IN_COLAB:
    files.download(str(audit_zip))
''')

put(18, """## Interpretation

Read `v9_validation.csv` and `run_manifest.json` before submitting. The candidate
must improve all four complete folds; otherwise its predictions never enter the
output. `v9_missing_rank_predictions.parquet` identifies every missing-AOBT row,
its baseline and model predictions, and whether the high-risk gate fired. The
notebook creates files locally in Colab and does not upload to the leaderboard.
""")

# Remove the trailing empty cell and normalize notebook metadata.
notebook["cells"] = [
    cell for cell in cells
    if cell["cell_type"] != "code" or "".join(cell["source"]).strip()
]
for index, cell in enumerate(notebook["cells"]):
    cell["id"] = f"v9-cell-{index:02d}"
    cell["metadata"] = {}
    if cell["cell_type"] == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
        compile("".join(cell["source"]), f"cell_{index}", "exec")

notebook["metadata"]["title"] = "PRC 2026 Taxi Out V9"
notebook["metadata"]["colab"] = {"name": OUT.name}
notebook["metadata"]["accelerator"] = "GPU"
OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")

manifest = {
    "notebook": OUT.name,
    "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
    "parent_public_rmse": 296.0774,
    "previous_best_public_rmse": 295.8242,
    "submission_filename": "peaceful-bridge_v9.parquet",
    "validated_pooled_baseline_rmse": 281.25385,
    "validated_pooled_candidate_rmse": 278.74626,
    "full_training_executed": False,
}
(ROOT / "prc_taxi_v9" / "build_manifest.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)
print(OUT)


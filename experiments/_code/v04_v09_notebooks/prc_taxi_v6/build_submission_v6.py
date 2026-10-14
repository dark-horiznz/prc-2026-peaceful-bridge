#!/usr/bin/env python3
"""Build the PRC 2026 peaceful-bridge V6 Colab notebook from executed V5."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "prc_taxi_v6/PRC_2026_Taxi_Out_Submission_v5_executed.ipynb"
OUTPUT = ROOT / "PRC_2026_Taxi_Out_Submission_v6.ipynb"
MANIFEST = ROOT / "prc_taxi_v6/build_manifest.json"


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return source.replace(old, new, 1)


def set_source(cell: dict, source: str) -> None:
    cell["source"] = source.splitlines(keepends=True)


def clean(notebook: dict) -> dict:
    result = copy.deepcopy(notebook)
    result["nbformat_minor"] = max(5, int(result.get("nbformat_minor", 0)))
    for cell in result["cells"]:
        cell.setdefault("metadata", {}).pop("execution", None)
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
    result.setdefault("metadata", {}).pop("widgets", None)
    result["metadata"]["title"] = "PRC 2026 Taxi Out — peaceful-bridge V6"
    return result


def build() -> dict:
    notebook = clean(json.loads(INPUT.read_text()))
    cells = notebook["cells"]
    set_source(
        cells[0],
        """# PRC Data Challenge 2026 — peaceful-bridge submission V6

V6 keeps the validated V5 proxy/residual architecture and adds an ensemble of
airport-specific residual specialists. Matched 500-tree backtests reduced
finite-proxy residual RMSE from 221.454 to 219.625 in January and from 268.694
to 266.696 in July at a 0.50 global/specialist blend.

The specialists are a conservative response to strong airport heterogeneity;
they do not use labels from 2026 or leaderboard-derived row adjustments. The
global residual tree cap is raised because both V5 validation curves were still
improving at the former 2,200-tree limit.
""",
    )

    controls = "".join(cells[2]["source"])
    controls = replace_once(controls, "SUBMISSION_VERSION = 5", "SUBMISSION_VERSION = 6", "version")
    controls = replace_once(controls, "MAX_TREES = 2200", "MAX_TREES = 3200", "tree cap")
    controls = replace_once(
        controls,
        "SEASON_RADIUS = 2  # Jan: Nov-Mar; Jul: May-Sep on a circular calendar",
        """SEASON_RADIUS = 2  # Jan: Nov-Mar; Jul: May-Sep on a circular calendar
AIRPORT_SPECIALIST_WEIGHT = 0.50
SPECIALIST_TREES = 600  # matched ablations used 400; full-fit budget is deliberately modest""",
        "specialist controls",
    )
    set_source(cells[2], controls)

    validation = "".join(cells[11]["source"])
    validation = replace_once(
        validation,
        """        residual_pred = proxy_train[fold_valid] + residual_model.predict(X_train.loc[fold_valid])
        # NaN placeholders are never used outside finite-proxy masks.
        residual_pred[~np.isfinite(proxy_train[fold_valid])] = direct_pred[~np.isfinite(proxy_train[fold_valid])]
        best_iterations_direct.append(max(100, direct_model.get_best_iteration() + 1))""",
        """        residual_pred = proxy_train[fold_valid] + residual_model.predict(X_train.loc[fold_valid])
        # NaN placeholders are never used outside finite-proxy masks.
        residual_pred[~np.isfinite(proxy_train[fold_valid])] = direct_pred[~np.isfinite(proxy_train[fold_valid])]

        global_residual_pred = residual_pred.copy()
        specialist_residual_pred = residual_pred.copy()
        valid_airports = train_meta.loc[fold_valid, "ADEP_mvt"].astype(str).to_numpy()
        train_airports = train_meta["ADEP_mvt"].astype(str).to_numpy()
        fold_valid_indices = np.flatnonzero(fold_valid)
        for airport in sorted(np.unique(valid_airports)):
            airport_fit = residual_fit & (train_airports == airport)
            airport_positions = np.flatnonzero(valid_airports == airport)
            airport_valid_indices = fold_valid_indices[airport_positions]
            specialist_model = fit_model(
                X_train.loc[airport_fit], residual_label[airport_fit],
                seed=SEED + holdout_month * 1009 + sum(map(ord, airport)),
                iterations=SPECIALIST_TREES,
            )
            specialist_residual_pred[airport_positions] = (
                proxy_train[airport_valid_indices]
                + specialist_model.predict(X_train.loc[airport_valid_indices])
            )
            del specialist_model
            gc.collect()
        finite_fold = np.isfinite(proxy_train[fold_valid])
        residual_pred[finite_fold] = (
            (1 - AIRPORT_SPECIALIST_WEIGHT) * global_residual_pred[finite_fold]
            + AIRPORT_SPECIALIST_WEIGHT * specialist_residual_pred[finite_fold]
        )
        print({
            "holdout": holdout_month,
            "global_residual_rmse": rmse(
                residual_label[fold_valid][finite_fold],
                global_residual_pred[finite_fold] - proxy_train[fold_valid][finite_fold],
            ),
            "specialist_blend_residual_rmse": rmse(
                residual_label[fold_valid][finite_fold],
                residual_pred[finite_fold] - proxy_train[fold_valid][finite_fold],
            ),
        })

        best_iterations_direct.append(max(100, direct_model.get_best_iteration() + 1))""",
        "validation specialist insertion",
    )
    set_source(cells[11], validation)

    final_training = "".join(cells[13]["source"])
    final_training = replace_once(
        final_training,
        """if np.isnan(residual_rank[finite_proxy_rank]).any():
    raise RuntimeError("Seasonal residual predictions did not cover every finite-proxy ranking row")
residual_rank[~finite_proxy_rank] = direct_rank[~finite_proxy_rank]

final_pred, rome_repair = apply_hybrid(""",
        """if np.isnan(residual_rank[finite_proxy_rank]).any():
    raise RuntimeError("Seasonal residual predictions did not cover every finite-proxy ranking row")

# V6 airport specialists: each model sees only one airport and the same
# season-local, label-filtered residual target as the global model.
global_residual_rank = residual_rank.copy()
specialist_residual_rank = residual_rank.copy()
train_airports = train_meta["ADEP_mvt"].astype(str).to_numpy()
rank_airports = rank_meta["ADEP_mvt"].astype(str).to_numpy()
specialist_model_count = 0
for target_month in VALIDATION_MONTHS:
    cyclic_distance = np.minimum(
        (train_month - target_month) % 12,
        (target_month - train_month) % 12,
    )
    seasonal_fit = (
        (cyclic_distance <= SEASON_RADIUS)
        & finite_proxy_train
        & np.isfinite(residual_label)
        & (np.abs(residual_label) <= 7200)
    )
    for airport in sorted(np.unique(rank_airports[rank_month == target_month])):
        airport_fit = seasonal_fit & (train_airports == airport)
        airport_rank = (rank_month == target_month) & (rank_airports == airport) & finite_proxy_rank
        if not airport_fit.any() or not airport_rank.any():
            continue
        specialist_model = fit_model(
            X_train.loc[airport_fit], residual_label[airport_fit],
            seed=SEED + target_month * 1009 + sum(map(ord, airport)),
            iterations=SPECIALIST_TREES,
        )
        specialist_residual_rank[airport_rank] = (
            proxy_rank[airport_rank] + specialist_model.predict(X_rank.loc[airport_rank])
        )
        specialist_model_count += 1
        del specialist_model
        gc.collect()

residual_rank[finite_proxy_rank] = (
    (1 - AIRPORT_SPECIALIST_WEIGHT) * global_residual_rank[finite_proxy_rank]
    + AIRPORT_SPECIALIST_WEIGHT * specialist_residual_rank[finite_proxy_rank]
)
residual_rank[~finite_proxy_rank] = direct_rank[~finite_proxy_rank]
print("Airport specialist models:", specialist_model_count)

final_pred, rome_repair = apply_hybrid(""",
        "production specialist insertion",
    )
    set_source(cells[13], final_training)

    manifest = "".join(cells[15]["source"])
    manifest = replace_once(
        manifest,
        '    "season_radius": SEASON_RADIUS,',
        '    "season_radius": SEASON_RADIUS,\n    "airport_specialist_weight": AIRPORT_SPECIALIST_WEIGHT,\n    "specialist_trees": SPECIALIST_TREES,\n    "specialist_model_count": specialist_model_count,',
        "manifest specialist fields",
    )
    set_source(cells[15], manifest)

    set_source(
        cells[16],
        """## V6 decision record

V5 improved the public score from 303.1095 to 297.5078. It is not saturated:
both seasonal residual validation curves were still improving at the 2,200-tree
cap. A generic transformer is therefore deferred. The matched V6 ablation keeps
the same V5 data and features and changes only the residual estimator:

- January: 221.454 global → 219.625 at a 0.50 airport-specialist blend.
- July: 268.694 global → 266.696 at the same blend.
- Full flight/callsign identity features were rejected (mixed across folds).
- Timestamp-precision features were rejected after a negative January result.

Preserve the generated parquet and `run_manifest.json`. If V6 does not improve
the public score, restore V5 before testing a set-attention model over local
airport/runway neighbour sequences.
""",
    )
    return notebook


def main() -> None:
    notebook = build()
    rendered = json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"
    OUTPUT.write_text(rendered)
    manifest = {
        "notebook": OUTPUT.name,
        "sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "parent_notebook": str(INPUT),
        "parent_public_rmse": 297.5078,
        "submission_filename": "peaceful-bridge_v6.parquet",
        "validated_change": "50/50 global and airport-specific residual ensemble",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(OUTPUT)
    print(manifest["sha256"])


if __name__ == "__main__":
    main()

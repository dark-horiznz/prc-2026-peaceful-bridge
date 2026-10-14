#!/usr/bin/env python3
"""Build the cleaned V7 Colab notebook from the user's executed V6 run."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUT = Path("<downloads>/PRC_2026_Taxi_Out_Submission_v6.ipynb")
OUTPUT = ROOT / "PRC_2026_Taxi_Out_Submission_v7.ipynb"
MANIFEST = ROOT / "prc_taxi_v7/build_manifest.json"


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"{label}: expected one match, found {count}")
    return source.replace(old, new, 1)


def remove_between(source: str, start: str, end: str, label: str) -> str:
    start_at = source.find(start)
    end_at = source.find(end, start_at)
    if start_at < 0 or end_at < 0:
        raise RuntimeError(f"{label}: boundary not found")
    return source[:start_at] + source[end_at:]


def set_source(cell: dict, source: str) -> None:
    cell["source"] = source.splitlines(keepends=True)


def clean(notebook: dict) -> dict:
    result = copy.deepcopy(notebook)
    result["nbformat_minor"] = max(5, int(result.get("nbformat_minor", 0)))
    for index, cell in enumerate(result["cells"]):
        cell["id"] = f"v7-cell-{index:02d}"
        cell.setdefault("metadata", {}).pop("execution", None)
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
    result.setdefault("metadata", {}).pop("widgets", None)
    result["metadata"]["title"] = "PRC 2026 Taxi Out — peaceful-bridge V7"
    return result


def build() -> dict:
    notebook = clean(json.loads(INPUT.read_text()))
    cells = notebook["cells"]
    set_source(
        cells[0],
        """# PRC Data Challenge 2026 — peaceful-bridge submission V7

V7 follows the evidence from the executed V6 notebook.  The mature 3,200-tree
global residual model beat the 50/50 airport-specialist blend on both held-out
months (215.833 vs 216.581 in January; 261.546 vs 262.735 in July), so the
specialists are removed.  The global cap rises to 4,800 because both residual
curves were still improving at 3,200 trees, and the final residual estimate
averages three seeds to reduce variance.

The high-impact Rome missing-AOBT repair and the validated direct/residual
hybrid are retained unchanged.  Rejected local experiments (all-season
training, arrival-label rolling summaries, duplicate-flight smoothing, and a
shallower tree) are deliberately absent from the submission pipeline.
""",
    )

    controls = "".join(cells[2]["source"])
    controls = replace_once(controls, "SUBMISSION_VERSION = 6", "SUBMISSION_VERSION = 7", "version")
    controls = replace_once(
        controls,
        "MAX_QUALITY = True              # two residual seeds; False is faster",
        "MAX_QUALITY = True              # three residual seeds; False is faster",
        "quality comment",
    )
    controls = replace_once(controls, "MAX_TREES = 3200", "MAX_TREES = 4800", "tree cap")
    controls = replace_once(controls, "EARLY_STOPPING = 150", "EARLY_STOPPING = 200", "early stopping")
    controls = replace_once(
        controls,
        "AIRPORT_SPECIALIST_WEIGHT = 0.50\nSPECIALIST_TREES = 600  # matched ablations used 400; full-fit budget is deliberately modest\n",
        "RESIDUAL_ENSEMBLE_SIZE = 3\n",
        "specialist controls",
    )
    set_source(cells[2], controls)

    validation = "".join(cells[11]["source"])
    validation = remove_between(
        validation,
        "        global_residual_pred = residual_pred.copy()\n",
        "        best_iterations_direct.append(max(100, direct_model.get_best_iteration() + 1))",
        "validation specialists",
    )
    set_source(cells[11], validation)

    final_training = "".join(cells[13]["source"])
    final_training = replace_once(
        final_training,
        "    seeds = [SEED + target_month * 101 + 11, SEED + target_month * 101 + 29] if MAX_QUALITY else [SEED + target_month * 101 + 11]",
        "    seed_offsets = [11, 29, 47][:RESIDUAL_ENSEMBLE_SIZE] if MAX_QUALITY else [11]\n    seeds = [SEED + target_month * 101 + offset for offset in seed_offsets]",
        "residual seeds",
    )
    final_training = remove_between(
        final_training,
        "# V6 airport specialists: each model sees only one airport and the same\n",
        "final_pred, rome_repair = apply_hybrid(",
        "production specialists",
    )
    final_training = replace_once(
        final_training,
        "if np.isnan(residual_rank[finite_proxy_rank]).any():\n    raise RuntimeError(\"Seasonal residual predictions did not cover every finite-proxy ranking row\")\n\nfinal_pred, rome_repair = apply_hybrid(",
        "if np.isnan(residual_rank[finite_proxy_rank]).any():\n    raise RuntimeError(\"Seasonal residual predictions did not cover every finite-proxy ranking row\")\nresidual_rank[~finite_proxy_rank] = direct_rank[~finite_proxy_rank]\n\nfinal_pred, rome_repair = apply_hybrid(",
        "missing proxy fallback",
    )
    set_source(cells[13], final_training)

    manifest = "".join(cells[15]["source"])
    manifest = manifest.replace('    "airport_specialist_weight": AIRPORT_SPECIALIST_WEIGHT,\n', "")
    manifest = manifest.replace('    "specialist_trees": SPECIALIST_TREES,\n', "")
    manifest = manifest.replace('    "specialist_model_count": specialist_model_count,\n', "")
    manifest = replace_once(
        manifest,
        '    "season_radius": SEASON_RADIUS,',
        '    "season_radius": SEASON_RADIUS,\n    "residual_ensemble_size": RESIDUAL_ENSEMBLE_SIZE,',
        "manifest ensemble",
    )
    set_source(cells[15], manifest)

    set_source(
        cells[16],
        """## V7 decision record

The submitted V6 score was **296.0464 RMSE** (rank 5 at the time supplied).
Its extra global-tree capacity helped, but the executed notebook contradicts
the pre-run specialist ablation: at full capacity, the specialist blend made
both validation folds worse.  V7 therefore uses only the stronger global
residual estimator, allows it to train beyond the previous cap, and averages
three final seeds.

Matched 500-tree local experiments rejected before V7:

- all non-holdout months: 226.795 vs 221.454 January residual RMSE;
- rolling observable arrival taxi labels: 222.622 vs 221.454;
- depth 8: 223.121 vs 221.454;
- FLIGHT_ID consistency: less than 0.001 RMSE change (only two eligible rows).

The dedicated missing-AOBT experiment improved ordinary fallback rows but did
not beat the existing aggregate January/July repair once rare one-day timestamp
corruptions were included, so it is not used here.  Preserve the V6 parquet as
a rollback and submit V7 as a new version rather than overwriting it.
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
        "source_notebook": str(INPUT),
        "source_public_rmse": 296.0464,
        "submission_filename": "peaceful-bridge_v7.parquet",
        "validated_change": "remove harmful full-capacity specialists",
        "extrapolated_change": "raise improving global cap to 4800 and average three final seeds",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(OUTPUT)
    print(manifest["sha256"])


if __name__ == "__main__":
    main()

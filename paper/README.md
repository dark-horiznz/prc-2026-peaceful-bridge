# Predicting Taxi-Out Times When the Recorded Off-Block Time Misleads

Experiment code, result values and figures for the paper by Aditya Singh (2026). The competition system it evaluates is in
[`../code/final_2026_10_10`](../code/final_2026_10_10). Licence: GNU GPL v3. To cite this work, see `CITATION.cff` in the
repository root.

## Where each result comes from

| In the paper | Script | Values |
|---|---|---|
| Data characterisation, Figures 2 to 6 | `scripts/data_analysis.py`, `scripts/figures_data.py` | `results/data_facts.json`, `results/*.csv` |
| Feature-group ablation and gating (Tables 3 and 4, Figure 8) | `scripts/ablation_models.py` | `results/results.json`: `references`, `features`, `mixture` |
| System ablation (Table 5, Figure 9) | `scripts/run_chain.sh`, `scripts/results.py` | `results/results.json`: `chain`, `total_delta` |
| Allocation of daily totals (Table 6, Figure 10) | `scripts/reconciliation.py`, `scripts/results.py` | `results/results.json`: `recon` |
| Validation protocol (Table 7, Section 7.5) | `scripts/nested_base.py`, `scripts/nested_gates.py`, `scripts/nested_summary.py`, `scripts/tree_count_check.py` | `results/nested.json`, `results/tree_count.json` |
| Residual error (Figure 11) | `scripts/results.py` | `results/results.json`: `anatomy` |

`results/feature_groups.json` lists all 227 inputs by group. `results/controlled_experiments.log` is the log of the ablation run.
Figures 1 and 7 are drawn in the LaTeX source of the paper.

## Running

The scripts need the PRC Data Challenge 2026 records, which are not redistributed here, and the intermediate files produced by
the competition pipeline. Without them the scripts document the method, and the result files can be checked against the paper.

| Variable | Meaning |
|---|---|
| `PRC_CODE` | the `code/` folder of this repository |
| `PRC_WORK` | working folder of the competition pipeline (movement table, base predictions, evidence, daily delay file) |
| `PRC_HEADS` | parquet file with the held-out branch predictions `p` and `n` |
| `PRC_CHAIN` | output folder of `run_chain.sh` |

1. `fetch_metar.py <dir>` downloads the weather reports, then `dump_train_features.py <base notebook> train_X.parquet` builds the inputs.
2. `ablation_models.py train_X.parquet $PRC_WORK/F_val_prestack.parquet <experiments>/work/ablation`
3. `run_chain.sh` rebuilds the held-out predictions stage by stage.
4. `reconciliation.py <simple|published|shuffled|oracle> <experiments>/work/recon <months>`
5. `nested_base.py train_X.parquet $PRC_WORK/F_val_prestack.parquet <experiments>/work/nested 0 1 <threads>`, then `nested_gates.py <experiments> <0..5> <standard|nested>` and `nested_summary.py <experiments>`
6. `data_analysis.py <experiments>/out`, `figures_data.py <experiments> <figures>` and `results.py <experiments> <figures>`

Python 3.14 with LightGBM, pandas, NumPy, PyArrow and Matplotlib was used.

"""Build a standalone Colab notebook from the clean V7 baseline."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'PRC_2026_Taxi_Out_Submission_v8.ipynb'
n = copy.deepcopy(json.loads((ROOT / 'PRC_2026_Taxi_Out_Submission_v7.ipynb').read_text()))
cells = n['cells']
def source(i): return ''.join(cells[i]['source'])
def put(i, s): cells[i]['source'] = s.splitlines(True)

def replace(s, a, b):
    assert s.count(a) == 1, a
    return s.replace(a, b)

put(0, '''# PRC 2026 — peaceful-bridge V8: timestamp explanations

Run all cells on Colab with a GPU and upload `prc-2026-datasets.zip` when prompted.
The notebook downloads `peaceful-bridge_v8.parquet` and an audit ZIP automatically.
No local project files, Drive setup, or credentials are required.

V7 scored 295.8242. V8 tests a new probabilistic timestamp mixture for missing-AOBT
flights. It combines ordinary taxi time, schedule-derived duration, and ordinary
taxi time plus one day. A day offset is a hypothesis, not a confirmed data repair.
All finite-AOBT predictions retain the V7 method.

January and July are primary evaluation folds; April and October are additional
confirmation folds. Each outer holdout is excluded from both expert and gate
training. Inner cross-fitting supplies ordinary predictions for gate training.
Every extreme label remains in evaluation. A fixed acceptance rule requires at
least 0.5 seconds full-fold RMSE improvement in **all four months**. If it fails,
V8 exports the V7-method baseline with the V8 filename. This is not guaranteed to
reproduce the previous parquet bit-for-bit because GPU fitting is stochastic.

Keep validation enabled for the first run. Four full baseline folds make this
more expensive than V7; the small timestamp models run on CPU alongside the GPU
baseline workflow. Colab runtime and RAM availability determine completion time.
The new method has not yet demonstrated a full-data or leaderboard improvement.
''')
s=source(2).replace('SUBMISSION_VERSION = 7','SUBMISSION_VERSION = 8')
s=s.replace('VALIDATION_MONTHS = (1, 7)', 'RANKING_MONTHS = (1, 7)\nVALIDATION_MONTHS = (1, 4, 7, 10)')
s += '\n# New model is never enabled without the four-fold acceptance report.\nUSE_TIMESTAMP_EXPERTS = False\n'
put(2,s)
put(10, '''## 4. Fixed V7 benchmark and four seasonal holdouts

The V7 hybrid configuration is frozen at weight 0.5, cap 7200, and Rome threshold
14000. V8 does not search these settings on its evaluation folds. Baseline early
stopping still uses each fold as in V7; new expert/gate tree budgets are fixed.
Validation uses one residual seed per fold; production retains V7's three seeds.
Consequently the acceptance report is an estimate, not a production-ensemble OOF score.
''')
s=source(11)
a=s.index('    # Select one global configuration')
b=s.index('    # Per-fold benchmark report',a)
s=s[:a]+'    SELECTED_CONFIG = DEFAULT_CONFIG.copy()\n    print("Frozen V7 configuration:", SELECTED_CONFIG)\n\n'+s[b:]
put(11,s)
helpers=(ROOT/'prc_taxi_v8/timestamp_experts.py').read_text()
validation='''
# Strict outer evaluation: no holdout targets enter timestamp model training.
timestamp_rows, timestamp_segments = [], []
if RUN_VALIDATION:
    for fold in fold_cache:
        month = fold['month']
        fit = (train_month != month) & ~finite_proxy_train & np.isfinite(y)
        valid = train_month == month
        missing = ~np.isfinite(fold['proxy'])
        baseline, _ = apply_hybrid(fold['direct'], fold['residual'], fold['proxy'],
                                   fold['meta'], **SELECTED_CONFIG)
        candidate = baseline.copy()
        print(f'Timestamp outer holdout {month:02d}: {fit.sum():,} training rows', flush=True)
        new_prediction, _ = timestamp_predict(
            X_train.loc[fit], y[fit], train_month[fit],
            X_train.loc[valid].iloc[np.flatnonzero(missing)], seed=SEED)
        candidate[missing] = new_prediction
        timestamp_rows.append(dict(month=month, rows=len(baseline),
            baseline_rmse=rmse(fold['y'], baseline),
            candidate_rmse=rmse(fold['y'], candidate),
            baseline_sse=float(np.sum((fold['y']-baseline)**2)),
            candidate_sse=float(np.sum((fold['y']-candidate)**2))))
        audit = fold['meta'][[ID_COL, 'ADEP_mvt']].copy()
        audit['target'] = fold['y']
        audit['missing_aobt'] = missing
        audit['baseline'] = baseline
        audit['candidate'] = candidate
        audit.to_parquet(OUTPUT_DIR / f'v8_oof_{month:02d}.parquet', index=False)
        for airport in sorted(audit.ADEP_mvt.unique()):
            for is_missing in (False, True):
                mask = (audit.ADEP_mvt == airport).to_numpy() & (missing == is_missing)
                if mask.any():
                    timestamp_segments.append(dict(month=month, airport=airport,
                        missing_aobt=is_missing, rows=int(mask.sum()),
                        baseline_sse=float(np.sum((fold['y'][mask]-baseline[mask])**2)),
                        candidate_sse=float(np.sum((fold['y'][mask]-candidate[mask])**2))))
    timestamp_report = pd.DataFrame(timestamp_rows)
    timestamp_report['gain'] = timestamp_report.baseline_rmse - timestamp_report.candidate_rmse
    USE_TIMESTAMP_EXPERTS = timestamp_acceptance(timestamp_report)
    display(timestamp_report)
    timestamp_report.to_csv(OUTPUT_DIR / 'v8_validation.csv', index=False)
    pd.DataFrame(timestamp_segments).to_csv(OUTPUT_DIR / 'v8_error_segments.csv', index=False)
    for column in ['baseline_sse', 'candidate_sse']:
        print(column, 'pooled RMSE:', np.sqrt(timestamp_report[column].sum()/timestamp_report.rows.sum()))
else:
    print('Validation disabled: exporting V7-method predictions; timestamp model stays OFF.')
print('Timestamp mixture accepted:', USE_TIMESTAMP_EXPERTS)
'''
s=source(13)
s=s.replace('np.median(best_iterations_direct)', 'np.median([best_iterations_direct[VALIDATION_MONTHS.index(m)] for m in RANKING_MONTHS]) if RUN_VALIDATION else np.median(best_iterations_direct)')
s=s.replace('np.median([best_iterations_direct[VALIDATION_MONTHS.index(m)] for m in RANKING_MONTHS]) if RUN_VALIDATION else np.median(best_iterations_direct) * 1.10', '(np.median([best_iterations_direct[VALIDATION_MONTHS.index(m)] for m in RANKING_MONTHS]) if RUN_VALIDATION else np.median(best_iterations_direct)) * 1.10')
s=s.replace('set(VALIDATION_MONTHS)', 'set(RANKING_MONTHS)').replace('for target_month in VALIDATION_MONTHS:', 'for target_month in RANKING_MONTHS:')
s += '''
# Preserve baseline predictions for a transparent comparison, irrespective of gate.
v7_baseline_rank = final_pred.copy()
if USE_TIMESTAMP_EXPERTS:
    fit = ~finite_proxy_train & np.isfinite(y)
    query = ~finite_proxy_rank
    expert_rank, expert_probabilities = timestamp_predict(
        X_train.loc[fit], y[fit], train_month[fit], X_rank.loc[query], seed=SEED)
    final_pred[query] = expert_rank
    probability_report = pd.DataFrame(expert_probabilities, columns=EXPERT_NAMES)
    probability_report.insert(0, ID_COL, rank_meta.loc[query, ID_COL].to_numpy())
    probability_report.to_parquet(OUTPUT_DIR / 'v8_timestamp_probabilities.parquet', index=False)
assert np.isfinite(final_pred).all() and (final_pred >= 0).all()
print('Final prediction method:', 'timestamp mixture + V7' if USE_TIMESTAMP_EXPERTS else 'V7 fallback')
'''
put(13,s)
s=source(15)
s=s.replace('    "submission": submission_name,', '    "submission": submission_name,\n    "timestamp_experts_enabled": USE_TIMESTAMP_EXPERTS,\n    "timestamp_acceptance_rule": "gain >= 0.5 RMSE in each of January, April, July, October",\n    "timestamp_validation": timestamp_rows,\n    "timestamp_expert_trees": EXPERT_TREES,\n    "timestamp_gate_trees": GATE_TREES,')
s += '''
# Bundle audit files with the submission so the next iteration has row-level evidence.
audit_zip = OUTPUT_DIR / 'peaceful-bridge_v8_audit.zip'
with zipfile.ZipFile(audit_zip, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    names = [submission_path, OUTPUT_DIR / 'run_manifest.json']
    if RUN_VALIDATION:
        names += [OUTPUT_DIR / 'v8_validation.csv', OUTPUT_DIR / 'v8_error_segments.csv']
        names += [OUTPUT_DIR / f'v8_oof_{m:02d}.parquet' for m in VALIDATION_MONTHS]
    if USE_TIMESTAMP_EXPERTS:
        names += [OUTPUT_DIR / 'v8_timestamp_probabilities.parquet']
    for path in names:
        archive.write(path, arcname=path.name)
print('Audit bundle:', audit_zip)
if IN_COLAB:
    files.download(str(audit_zip))
'''
put(15,s)
put(16, '''## Interpretation

Read `v8_validation.csv` and `run_manifest.json` before submitting. A rejected
mixture is a useful negative experiment; its predictions never enter the output.
The audit ZIP retains out-of-fold predictions for error analysis, airport/missingness
squared-error totals, and the final submission. Only upload the submission parquet
to the competition bucket. This notebook does not upload to the leaderboard.
''')
def codecell(s): return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=s.splitlines(True))
cells[12:12] = [codecell(helpers), codecell(validation)]
for i,c in enumerate(cells):
    c['id']=f'v8-cell-{i:02d}'
    c['metadata']={}
    if c['cell_type']=='code':
        c['outputs']=[]; c['execution_count']=None
        compile(''.join(c['source']), f'cell_{i}', 'exec')
n['metadata']['title']='PRC 2026 Taxi Out V8'
n['metadata']['colab']={'name':OUT.name}
n['metadata']['accelerator']='GPU'
OUT.write_text(json.dumps(n,indent=1,ensure_ascii=False)+'\n')
(ROOT/'prc_taxi_v8/build_manifest.json').write_text(json.dumps(dict(
    notebook=OUT.name, sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),
    parent_public_rmse=295.8242, submission_filename='peaceful-bridge_v8.parquet',
    full_training_executed=False),indent=2)+'\n')
print(OUT)

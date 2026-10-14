"""Assemble complete tables and select only qualifying cross-month candidates."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluate import evaluate
ROOT=Path(__file__).resolve().parent

def markdown(frame):
    # Keep report generation independent of optional tabulate.
    vals=[list(map(str,frame.columns))]+[list(map(str,row)) for row in frame.to_numpy()]
    rows=['| '+' | '.join(vals[0])+' |','| '+' | '.join(['---']*len(vals[0]))+' |']
    rows+=['| '+' | '.join(row)+' |' for row in vals[1:]]
    return '\n'.join(rows)

def main():
    paths=sorted((ROOT/'results').glob('*_oof.parquet'))
    meta=pd.read_parquet(ROOT/'cache/meta.parquet');meta=meta[meta.fold!='rank'].reset_index(drop=True)
    cs={}
    for p in paths:
        d=pd.read_parquet(p)
        assert np.array_equal(d.MVT_ID,meta.MVT_ID) and np.array_equal(d.fold,meta.fold)
        for col in d.columns:
            if col not in ['MVT_ID','fold'] and np.isfinite(d[col]).all():cs[col]=d[col].to_numpy()
    metrics=evaluate(cs,'combined')
    summary=metrics[(metrics.group=='overall')&(metrics.subset=='ordinary')].copy()
    summary['winning_folds']=[int(((metrics.group=='fold')&(metrics.subset=='ordinary')&(metrics.model==r.model)&(metrics.alpha==r.alpha)&(metrics.improvement_pct>0)).sum()) for r in summary.itertuples()]
    summary['qualifies']=(summary.improvement_pct>=1)&(summary.winning_folds>=4)
    summary=summary.sort_values('mse')
    summary.to_csv(ROOT/'results/qualification.csv',index=False)
    valid=summary[summary.qualifies & ~summary.model.str.endswith('_masked')]
    winner=None if not len(valid) else valid.iloc[0]
    choice=None if winner is None else {'model':str(winner.model),'alpha':float(winner.alpha),'ordinary_mse':float(winner.mse),'ordinary_gain_pct':float(winner.improvement_pct),'winning_folds':int(winner.winning_folds)}
    (ROOT/'results/selection.json').write_text(json.dumps(choice,indent=2))
    nn=summary[summary.model.isin(['attention','interaction_nn']) & summary.qualifies];bl=summary[summary.model=='aggregate_lgbm']
    nnvalue=bool(len(nn) and len(bl) and nn.iloc[0].mse<bl.iloc[0].mse)
    nntxt='The attention family qualifies and beats the strongest shrinkage of the aggregate baseline.' if nnvalue else 'The attention family has not demonstrated qualifying value over the aggregate baseline.'
    text=['# Local set-attention stacker study', '',nntxt,'']
    if choice:text += [f"Best qualifying correction: **{choice['model']} × {choice['alpha']:g}**, ordinary MSE reduction **{choice['ordinary_gain_pct']:.3f}%**, with **{choice['winning_folds']}/6** folds improving.",'']
    else:text+=['**No qualifying correction.** No final ranking correction is authorized by the result gate.','']
    text+=['## Method','',
        'Inputs are the supplied local all-movement table and E OOF/ranking predictions. All 2,085,047 labelled 2025 departures and all 344,841 unlabelled 2026 departures match unique MVT_IDs. All metrics use every applicable row; ordinary means exactly y ≤ 7200 (negative labels remain included). RMSE is in seconds; MSE is in seconds².', '',
        'For each month pair (1–7, 2–8, 3–9, 4–10, 5–11, 6–12), each model trains on all departures in the other ten months and predicts all held-out departures. The training target is clip(y − E, −1800, 1800). Predicted correction is also clipped to ±1800; scores include E + correction and E + 0.5 × correction. No hard override is skipped. The exact supplied E OOF predictions are the base throughout; this is a stacker evaluation conditional on those supplied predictions, not a retraining or nested audit of E. Hyperparameters and epoch counts are fixed across folds; no held-out fold is used for early stopping.', '',
        '**Control:** LightGBM using only E_pred and airport. **Own LightGBM:** E_pred, own schedule/NM time offsets, hour/weekday, and airport/runway/stand/aircraft/operator/wake/destination categories. **Aggregate LightGBM:** adds 112 features from departure E predictions over before/after airport, runway and stand windows (5/15/60 minutes; stand 15/60): count, mean, standard deviation, maximum, predicted queue occupancy at takeoff and at the target inferred off-block, and predicted-block/takeoff order inversions. These use inferred departure off-block = takeoff − E_pred. A few count denominators overlap existing E context; the principal new signals are E-prediction distributions and inferred queue state. The provided context feature parquets are inspected for their schemas but never joined or reused. All tree fits use 400 trees, learning rate 0.04, minimum leaf size 250, lambda 30, alpha 1, max bin 63, 31 leaves (control 15), feature sampling 0.9 and row sampling 0.85.', '',
        '**Attention:** a conditional permutation-invariant flight-set network. Thirty-six slots select up to eight departures before and after on the same runway, four departures before and after anywhere at the airport, four airport arrivals before and after, and two same-stand arrivals before and after. All are within ±60 minutes; self rows, timestamp ties for those slots, and repeated movements are excluded. Mean distinct valid neighborhood size is 26.04. This is a sampled neighborhood, not every movement in a busy airport window. Shared category embeddings (dimension 4), own MLP (64→32), token MLP (48→32), four query-conditioned attention heads (dimension 8), masked mean pooling and a context MLP predict the residual. Relations include relative movement time, runway/stand/operator/type matches, inferred departure block or observed arrival in-block relative to the target, and schedule/NM order inversions. There is no quadratic token-to-token self-attention. Arrival taxi-in and in-block are used; departure block and taxi labels are excluded. E predictions for neighboring departures are supplied model outputs. **Own NN** trains the same own encoder and own residual head without neighbors. The masked-attention diagnostic zeroes neighbor masks at inference and is not a separately fitted baseline.', '',
        'Neural fitting uses AdamW, initial learning rate 0.001 with cosine decay to 0.0002, weight decay 0.0005, gradient norm clip 5, batch 1024, residual scaling 600 seconds, and six epochs over all training rows. Each fold has a fresh seed/model. Categorical dictionaries use movement covariates from both years without targets. Airport-qualified stand and runway IDs prevent cross-airport collisions. Training and evaluation use CPU because torch.backends.mps.is_available() is false in this process despite an MPS-enabled PyTorch build. Two training jobs use three CPU threads each; generated data and results remain local. No network, Kaggle, leaderboard or submission operation is performed.', '',
        'The qualification gate is ≥1% row-weighted ordinary MSE improvement overall and strictly positive ordinary MSE improvement in at least four of six folds. Both required shrinkages are evaluated; this is exploratory selection across the reported variants. Neural value additionally requires beating the best aggregate-baseline shrinkage. Full fitting is performed only for a selected qualifying correction.', '',
        '## Overall ordinary-row results','',markdown(summary[['model','alpha','mse','rmse','improvement_pct','winning_folds','qualifies']].round({'mse':2,'rmse':3,'improvement_pct':3})), '',
        '## Overall all-row results','',markdown(metrics[(metrics.group=='overall')&(metrics.subset=='all')][['model','alpha','E_mse','E_rmse','mse','rmse','improvement_pct']].round({'E_mse':2,'E_rmse':3,'mse':2,'rmse':3,'improvement_pct':3})),'',
        '## Required fold and airport tables','', 'Every cell is **MSE (RMSE)**. E is the identical base for every model. Complete ablation tables, gains and row counts are in `results/combined_metrics.csv`.','']
    models=[m for m in ['control','aggregate_lgbm','attention','interaction_nn'] if m in cs]
    for group,title in [('fold','Month-pair folds'),('airport','All-month airports'),('jan_jul_airport','Jan+Jul airports')]:
        for subset in ['all','ordinary']:
            z=metrics[(metrics.group==group)&(metrics.subset==subset)]
            if not len(z):continue
            output=[]
            for key in z.key.unique():
                zz=z[z.key==key];first=zz.iloc[0]
                row={'group':key,'n':int(first.n),'E':f'{first.E_mse:.2f} ({first.E_rmse:.3f})'}
                for model in models:
                    for alpha in [1,.5]:
                        r=zz[(zz.model==model)&(zz.alpha==alpha)].iloc[0]
                        row[f'{model} × {alpha:g}']=f'{r.mse:.2f} ({r.rmse:.3f})'
                output.append(row)
            text += [f'### {title}: {subset} rows','',markdown(pd.DataFrame(output)),'']
    text+=['## Validation, failures and limits','',
        'Validated: unique and complete target IDs; exact E/fold/label alignment; finite feature tensors; zero departure block/taxi values with missing flags in tensors; sampled neighbors at the same airport within 60 minutes, with no self or duplicate inputs; poisoning every departure target to NaN leaves all batch inputs unchanged; set permutation changes output by <1e-5. Details: `results/validation.json`.', '',
        'The calibration control worsens ordinary MSE at both shrinkages. Its flexible one-dimensional calibration is not useful in this cross-month test. Initial data preparation encountered pandas categorical missing-value handling, fixed by converting categorical identifiers before filling missing values. An initial scoring assertion checked dictionary length rather than correction length; fixed before calculating any reported metrics and the complete control predictions were reused. MPS acceleration could not be used. These failures and raw logs are preserved under `results/`.', '',
        'Covariates may include future movements relative to the target takeoff because the task explicitly permits ±60-minute neighborhoods and 2026 arrivals’ observed in-block/taxi-in. This is an offline challenge model, not a live takeoff-time forecaster. Sparse/rare categorical embeddings, the limited sampled set, and month-dependent E behavior remain possible generalization limits. The supplied E predictions are OOF for each departure’s own month pair; base predictions used for other training-month rows come from other E folds. No departure label is directly propagated through the new features. A fully nested base-stacker experiment would require new E fits, outside the supplied artifacts.', '',
        'The correction objective clips large residual targets, but required scoring uses uncapped y and all rows; ordinary scoring removes only y > 7200. This distinction makes all-row and ordinary-row results materially different. No 2026 labels or metric exist locally.','',
        '## Reproduce','',
        'Use `<project_root>/.venv/bin/python` from this directory. Run `prepare.py`, `train_lgbm.py --threads 3`, `train_attention.py --threads 3 --epochs 6`, `train_attention.py --kind own_nn --threads 3 --epochs 6`, `validate.py`, then `make_report.py`. Run the two trainers together only with the combined six-thread cap. Final fit, when qualifying: `fit_final.py`. Scripts default to writing only alongside themselves. `cache/` contains label-free predictors plus separate metadata/targets; `models/` contains fold models; `results/` contains OOF research predictions, logs, metrics and validation. Research OOF files are not final ranking artifacts.','']
    (ROOT/'REPORT.md').write_text('\n'.join(text))
    print('selection',choice,'nn_value',nnvalue,flush=True)

if __name__=='__main__': main()

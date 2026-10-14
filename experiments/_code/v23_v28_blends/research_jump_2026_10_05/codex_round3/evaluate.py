#!/usr/bin/env python3
"""Six month-pair residual evaluation, local-only and restartable.

Fits ALL 2025 rows to clip(y-F,+/-1800); evaluates ordinary and all rows.
No held-out early stopping or row subsampling. Candidate joins are 1:1 by ID.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='6'
import argparse, gc, json, math, time, resource, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
pa.set_cpu_count(6)
pa.set_io_thread_count(6)
from lightgbm import LGBMRegressor

VAL='<scratch>'
PAIRS=['1-7','2-8','3-9','4-10','5-11','6-12']
PARAMS=dict(objective='regression',n_estimators=300,learning_rate=.04,num_leaves=31,min_child_samples=240,subsample=.9,subsample_freq=1,colsample_bytree=.9,reg_alpha=.1,reg_lambda=4.,max_bin=127,n_jobs=4,verbosity=-1,force_col_wise=True)
def log(s): print(time.strftime('%H:%M:%S'),s,flush=True)

def path_for(name):
    a=Path(f'candidate_{name}.parquet')
    return a if a.exists() else Path(f'feature_table_{name}.parquet')

def fit(name,val,threads):
    final=Path(f'oof_correction_{name}.npy')
    if final.exists(): return np.load(final)
    X=pd.DataFrame({'F':val.final.to_numpy(dtype='float32'),'apt':val.apt.astype('category')})
    if name!='control':
        f=pd.read_parquet(path_for(name)).set_index('MVT_ID')
        assert f.index.is_unique
        assert val.MVT_ID.isin(f.index).all(), 'Missing movement IDs in candidate table'
        f=f.reindex(val.MVT_ID.to_numpy())
        f=f.reset_index(drop=True)
        X=pd.concat([X,f],axis=1);del f
    r=np.clip(val.y.to_numpy()-val.final.to_numpy(),-1800,1800).astype('float32')
    correction=np.full(len(val),np.nan,dtype='float32')
    fold=val.fold.astype(str).to_numpy();importance=[]
    Path(f'execution_{name}.json').write_text(json.dumps({'parameters':PARAMS|{'n_jobs':threads},'fold_seeds':[20261006+i for i in range(6)],'inputs':list(X.columns)},indent=2))
    for i,pair in enumerate(PAIRS):
        cp=Path(f'partial_{name}_{pair}.npy');ip=Path(f'importance_{name}_{pair}.csv');va=fold==pair;tr=~va
        if cp.exists():
            correction[va]=np.load(cp);log(f'{name} {pair}: resumed');continue
        log(f'{name} {pair}: fitting {tr.sum()} train, {va.sum()} held-out; {X.shape[1]} inputs')
        t0=time.monotonic()
        params=PARAMS|{'n_jobs':threads,'random_state':20261006+i}
        model=LGBMRegressor(**params)
        model.fit(X.loc[tr],r[tr],categorical_feature=['apt'])
        correction[va]=model.predict(X.loc[va],num_threads=threads).astype('float32')
        np.save(cp,correction[va])
        pd.DataFrame({'feature':X.columns,'gain':model.booster_.feature_importance('gain'),'splits':model.booster_.feature_importance('split')}).to_csv(ip,index=False)
        err=val.y.to_numpy()[va]-(val.final.to_numpy()[va]+correction[va]);ordinary=val.y.to_numpy()[va]<=7200
        log(f'{name} {pair}: {time.monotonic()-t0:.1f}s; ordinary RMSE={np.sqrt(np.mean(err[ordinary]**2)):.4f}')
        del model;gc.collect()
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1e9 if sys.platform=='darwin' else 1e6)
        log(f'{name}: process peak RSS {peak:.3f} GB')
        assert peak<10, 'Memory budget exceeded'
    assert np.isfinite(correction).all()
    np.save(final,correction)
    importance=pd.concat([pd.read_csv(f'importance_{name}_{pair}.csv') for pair in PAIRS]).groupby('feature',as_index=False).sum().sort_values('gain',ascending=False)
    importance.to_csv(f'importance_{name}.csv',index=False)
    Path('model_parameters.json').write_text(json.dumps(PARAMS|{'fold_seeds':[20261006+i for i in range(6)],'training_population':'all 2025 departures','held_out_early_stopping':False},indent=2))
    del X;gc.collect()
    return correction

def groups(val):
    apt=val.apt.astype(str).to_numpy();fold=val.fold.astype(str).to_numpy()
    yield 'overall','ALL','ALL',np.ones(len(val),bool)
    for a in sorted(set(apt)):yield 'airport',a,'ALL',apt==a
    for f in PAIRS:yield 'fold','ALL',f,fold==f
    for a in sorted(set(apt)):
        for f in PAIRS:yield 'airport_fold',a,f,(apt==a)&(fold==f)

def score(val):
    y=val.y.to_numpy();F=val.final.to_numpy();ordinary=y<=7200;records=[]
    gs=list(groups(val))
    available=[p.name[len('oof_correction_'):-4] for p in Path('.').glob('oof_correction_*.npy')]
    for name in ['F']+sorted(available):
        c=np.zeros(len(val)) if name=='F' else np.load(f'oof_correction_{name}.npy')
        for shrink in ([0.] if name=='F' else [1.,.5]):
            sq=(y-(F+shrink*c))**2
            for scope,popmask in [('ordinary',ordinary),('all',np.ones(len(val),bool))]:
                for group,apt,fold,gmask in gs:
                    mask=gmask&popmask;mse=float(sq[mask].mean())
                    records.append(dict(family=name,shrink=shrink,scope=scope,group=group,airport=apt,fold=fold,n=int(mask.sum()),mse=mse,rmse=math.sqrt(mse)))
    scores=pd.DataFrame(records)
    ctrl=scores[scores.family=='control'].set_index(['shrink','scope','group','airport','fold']).mse
    scores['control_mse']=[ctrl.get((r.shrink,r.scope,r.group,r.airport,r.fold),np.nan) for r in scores.itertuples()]
    scores['mse_gain_pct']=100*(1-scores.mse/scores.control_mse)
    base=scores[scores.family=='F'].set_index(['scope','group','airport','fold']).mse
    scores['F_mse']=[base.get((r.scope,r.group,r.airport,r.fold),np.nan) for r in scores.itertuples()]
    scores['mse_gain_vs_F_pct']=100*(1-scores.mse/scores.F_mse)
    scores.to_csv('scores.csv',index=False)
    q=[]
    for name in available:
        if name=='control':continue
        for shrink in [1.,.5]:
            s=scores[(scores.family==name)&(scores.shrink==shrink)&(scores.scope=='ordinary')]
            overall=s[s.group=='overall'].iloc[0];wins=int((s[(s.group=='fold')].mse_gain_pct>0).sum())
            hit=[]
            for row in s[s.group=='airport'].itertuples():
                awins=int((s[(s.group=='airport_fold')&(s.airport==row.airport)].mse_gain_pct>0).sum())
                if row.mse_gain_pct>=3 and awins>=4:hit.append(row.airport)
            qualified=(overall.mse_gain_pct>=1 and wins>=4) or bool(hit)
            q.append(dict(family=name,shrink=shrink,overall_gain_pct=overall.mse_gain_pct,overall_fold_wins=wins,qualifying_airports=','.join(hit),qualifies=qualified))
            if qualified:
                dest=Path(f'feature_table_{name}.parquet')
                if not dest.exists():os.link(path_for(name),dest)
    qualifications=pd.DataFrame(q)
    qualifications.to_csv('qualification.csv',index=False)
    write_report(scores,qualifications)
    return scores,qualifications

DESCRIPTIONS={
 'queue':'42 features: active T−F intervals at own estimated pushback/midpoint/takeoff, airport/runway/stand-prefix groups; occupancy, heavy share, mean F, mean age, earlier-pushback/later-takeoff count, cleared aircraft, inflow, winter occupancy. Exact supplied F is used (no taxi-duration clipping).',
 'rotation':'17 features: hex, fallback normalized registration; previous observed takeoff/delay at any sampled airport and locally, departures observed today. ADS-B previous landing matched to same-aircraft-type arrival within 120 s, rejecting near ties (<15 s separation); inbound schedule delay/taxi-in, scheduled turn and stand/operator agreement. These are inferred links, not a provided arrival-tail registry.',
 'ops':'88 features: strictly preceding 1/3 h takeoff−schedule and arrival in-block−schedule state at takeoff and predicted pushback. Airline, airport and stand-prefix (handler proxy) means/SD/late fractions/counts, plus airline minus airport contrasts. Delays clipped to [−7200,21600] s.',
 'banks':'58 features: same-airline, airport and airline×runway schedule clusters ±15/30/60 min, before/after counts, heavy shares, other movements’ mean takeoff−schedule delay, schedule spacing and winter-bank interaction. Full observed takeoff context in a schedule-defined cohort is intentional.',
 'nmstate':'108 features: strictly preceding 1/3 h T−AOBT/EOBT/IOBT/LOBT state by airport/airline/runway; mean/SD/count/fraction above 900 s; own-minus-recent gap contrasts. Gap metrics clipped to [−3600,7200] s. This is neighbor NM timing state, not a re-addition of own timing gaps.'}
DESCRIPTIONS.update({
 'trace_state':'72 features: strictly preceding high-confidence external ADS-B taxi_left_st−F proxy disagreement, clipped ±1800 s, over 15 min/1 h/3 h by airport/airline/runway at takeoff and predicted pushback. Counts, means, SD and >900 s fractions. Own event excluded. No official departure block/label is used; these are external trace proxy discrepancies.',
 'trace_queue':'39 features: neighbor pushback estimated from high-confidence ADS-B taxi_left_st (30–7200 s, uncertainty≤60 s, ≥5 points), otherwise F. Queries stay at target T−F and T. Airport/runway/stand-prefix occupancy, ages, heavies, observed-trace shares/discrepancy and contrasts against the F-only queue.'})
DESCRIPTIONS.update({
 'airline_queue':'28 features: F-predicted active taxi intervals grouped by airport×airline and airport×airline×stand-prefix. This tests airline/handler concurrency, distinct from scheduled bank size and airport/runway queue totals.',
 'service_history':'32 features: strictly previous recurring-flight takeoff−schedule and T−AOBT state over 1/3/7/28 days, queried at target T−F. No actual departure taxi/block values. Flight number is a service key, not tail identity.',
 'runway_sequence':'32 features: prior movement arrival/dep and wake sequence, consecutive arrival/dep streaks, phase changes, headways conditioned on prior arrival/heavy, heavy spacing and arrivals/heavies during predicted taxi. Airport and physical runway (opposite runway ends normalized); strict prior timestamps exclude self.'})
DESCRIPTIONS.update({
 'banks_structure':'49-feature ablation of banks: removes all other movements’ takeoff-delay means, retaining schedule-only cluster/count/spacing/heavy/winter information.',
 'ops_airline':'40-feature ablation of ops: airline state and airline-minus-airport contrasts only; removes raw airport and stand-prefix proxy state.',
 'queue_position':'18-feature ablation of queue: estimated occupancy, position, cleared-ahead, inflow and net growth only; removes means/ages/heavy fractions and winter interactions.'})
DESCRIPTIONS['arrival_ground']='44 features: arrivals with landing≤query<in-block at target T−F and T, by airport/physical runway/stand-prefix/exact stand. Counts, heavy share, mean elapsed/remaining taxi-in and total taxi-in; airport/area incoming-minus-outgoing occupancy. Actual arrival block is allowed; zero/negative or >4 h arrival-taxi intervals are excluded. This is concurrent inbound ground occupancy, not fixed-window arrival pressure.'

def mdtable(df,cols,labels=None):
    labels=labels or cols
    lines=['| '+' | '.join(labels)+' |','|'+'|'.join(['---']*len(cols))+'|']
    for row in df[cols].itertuples(index=False,name=None):
        vals=[]
        for v in row:
            vals.append(f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v))
        lines.append('| '+' | '.join(vals)+' |')
    return '\n'.join(lines)

def write_report(scores,q):
    names=sorted(set(scores.family)-{'F'})
    lines=['# Local residual-feature research — PRC 2026','',
    'Started 2026-10-06 14:28 UTC; deadline 16:08 UTC. Last updated '+time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime())+'. All experiments are local; input files are read-only and outputs are in this directory. No network or submission actions.', '',
    '## Results and qualification','',
    'Positive gain means lower MSE than F + airport control at the **same shrink**. Qualifies if ordinary MSE improves ≥1% overall with ≥4/6 positive folds, or ≥3% at one airport with ≥4/6 positive airport folds. A fold win means any positive MSE improvement; the percentage threshold applies to the pooled population. Both shrink values are reported, not chosen independently per fold.', '']
    if len(q):lines.append(mdtable(q,['family','shrink','overall_gain_pct','overall_fold_wins','qualifying_airports','qualifies']))
    else:lines.append('Control complete; candidate experiments pending.')
    if len(q):
        qq=q[q.qualifies]
        if qq.empty:lines.insert(6,f'**No completed feature set meets the requested criterion.** {q.family.nunique()} sets evaluated at both shrink values.\n')
        else:lines.insert(6,'**Qualifying sets:** '+', '.join(sorted(qq.family.unique()))+'. See the screening table and saved feature_table parquets below.\n')
        best=q.sort_values('overall_gain_pct',ascending=False).iloc[0]
        metric=scores[(scores.family==best.family)&(scores.shrink==best.shrink)&(scores.scope=='ordinary')&(scores.group=='overall')].iloc[0]
        lines.insert(7,f'Largest pooled ordinary MSE gain **relative to its same-shrink control**: **{best.family} at shrink {best.shrink:g}**, {best.overall_gain_pct:.3f}%, {int(best.overall_fold_wins)}/6 positive folds, RMSE {metric.rmse:.6f} s. Uncorrected F is 189.896416 s.\n')
        lowest=scores[(scores.scope=='ordinary')&(scores.group=='overall')&(~scores.family.isin(['control','F']))].sort_values('rmse').iloc[0]
        lines.insert(8,f'Lowest candidate ordinary RMSE: **{lowest.family} at shrink {lowest.shrink:g}**, **{lowest.rmse:.6f} s**, {lowest.mse_gain_pct:.3f}% MSE improvement vs control and {lowest.mse_gain_vs_F_pct:.3f}% vs F. Screening decisions use control; absolute performance is shown to avoid mistaking control calibration loss for a gain over F.\n')
    lines+=['','## Population and fixed protocol','',
    '- 2,085,047 training departures, 344,841 2026 departures; unique movement ID joins. Six month pairs: 1-7, 2-8, 3-9, 4-10, 5-11, 6-12. No train/held-out month overlap.',
    '- Training target: clip(y−F, −1800,1800) on **all** 2025 rows. Score separately ordinary y≤7200 and all rows. Negative labels are retained per the supplied definition.',
    '- Fixed LightGBM: 300 trees, learning rate .04, 31 leaves, min child 240, max bin 127, row/column fractions .9, L1 .1/L2 4. Same fold seeds for every experiment, ≤6 threads. No held-out early stopping, no tuning by fold and no training subsampling beyond the fixed tree row fraction.',
    '- Control: F + categorical airport. Candidates add only their family. Existing runway-order/same-stand arrival tables are not re-added. All supplied 2025 F predictions are OOF; 2026 F predictions are supplied rank predictions.',
    '- Feature builder never reads departure BLOCK_TIME_UTC or TAXITIME_SEC. Arrival block is read through an ARR-only filter. y is read only by the evaluator. UTC datetime microseconds are explicitly converted to nanoseconds before Unix seconds.',
    '- Previous-event state uses strict event time < query time, excluding self and same-timestamp movements. Schedule-centered banks intentionally use the available complete movement context. This is retrospective competition inference, not a claim of live pre-takeoff availability.', '',
    '## Overall RMSE (seconds) and MSE gain vs control','']
    summary=scores[scores.group=='overall']
    lines.append(mdtable(summary,['family','shrink','scope','n','mse','rmse','mse_gain_pct','mse_gain_vs_F_pct']))
    lines+=['','## Feature families','']
    for name in names:
        if name=='control':continue
        f=path_for(name);count=len(pq.ParquetFile(f).schema_arrow.names)-1
        lines.append(f'- **{name}** ({count} features): '+DESCRIPTIONS.get(name,'Combination or restricted feature subset; see feature_blocks.json.'))
    lines+=['','## Per-airport results','',
    'Each row pairs ordinary and all-row metrics for the same family/shrink/airport. All-row gains can differ because rare extreme labels dominate squared error. Full row counts and MSE are in scores.csv.','']
    def joined(group):
        ss=scores[scores.group==group];ix=['family','shrink','airport','fold']
        o=ss[ss.scope=='ordinary'][ix+['rmse','mse_gain_pct']].rename(columns={'rmse':'ordinary_rmse','mse_gain_pct':'ordinary_gain_pct'})
        a=ss[ss.scope=='all'][ix+['rmse','mse_gain_pct']].rename(columns={'rmse':'all_rmse','mse_gain_pct':'all_gain_pct'})
        return o.merge(a,on=ix,validate='one_to_one')
    lines.append(mdtable(joined('airport'),['family','shrink','airport','ordinary_rmse','ordinary_gain_pct','all_rmse','all_gain_pct']))
    lines+=['','## Per-fold results','']
    lines.append(mdtable(joined('fold'),['family','shrink','fold','ordinary_rmse','ordinary_gain_pct','all_rmse','all_gain_pct']))
    lines+=['','Airport × fold results for both populations and shrink values are included in **scores.csv** (group=airport_fold). Qualification uses these joint results, not just the pooled airport scores.','',
    '## Feature importance and null results','']
    for name in names:
        if name=='control':continue
        imp=pd.read_csv(f'importance_{name}.csv')
        top=imp[~imp.feature.isin(['F','apt'])].head(8)
        lines.append(f'- **{name}** most-used features by summed training gain: '+', '.join(top.feature)+'.')
        if len(q) and not q[q.family==name].qualifies.any():lines.append(f'  **Null by the requested criterion:** {name} qualifies at neither shrink. Small gains are not presented as qualifying discoveries.')
    lines+=['','## Artifacts','',
    '- build_features.py: reproducible feature construction; evaluate.py: evaluation and incremental report writer.',
    '- departure_index.parquet: full train/rank ID order, airport, F and month; candidate_*.parquet: all tested families, including nulls.',
    '- feature_table_*.parquet: qualifying families only, with MVT_ID + candidate features for **all 2025 and 2026 departures**. They are local hard links to the candidate files, so no duplicate data storage.',
    '- scores.csv: ordinary/all scores overall, airport, fold and airport×fold at both shrink values; qualification.csv: threshold decisions.',
    '- oof_correction_*.npy: corrections in exact supplied prc_F_val12.parquet ID order; partial_*: restart checkpoints.',
    '- importance_*.csv, profile_*.csv, data_profile.json and model_parameters.json: training importance, missingness, source audit and fixed settings.', '',
    '## Limitations and validation status','',
    '- Research is exploratory across several families and two shrinks; these folds are not an untouched final confirmation set. A qualification is the user’s screening rule, not statistical significance or a leaderboard result.',
    '- Supplied F is held fixed. Queue features use each movement’s provided OOF prediction rather than freshly nested F fits; the user-requested setup does not establish strict independence of neighbor F predictions from an outer held-out month pair.',
    '- ADS-B identity covers about 61%; previous landing/in-block about 19.5%. Rotation counts refer to observed departures in the ten-airport dataset, not every leg flown. Handler identity is unavailable; stand-prefix state is an explicitly labeled proxy.',
    '- Genuine production lift requires integrating the saved features into the intended stack and checking interactions. A residual-family result need not translate one-for-one into a base-model gain.',
    '- No 2026 scoring or residual correction submission is performed. Additional independent feature-value and score arithmetic checks are recorded in validation.json when completed.','']
    if Path('validation.json').exists():
        v=json.loads(Path('validation.json').read_text())
        lines+=['## Independent validation','',f"Validation status: **{v['status']}**, {v['checks_passed']} checks. Deterministic brute-force comparisons use {v['sample_rows']} rows spanning both years and all ten airports; metric arithmetic uses completed overall scores. See validate_results.py and validation.json.",'',
        'Tail-arrival matching consistency (not ground-truth identity precision): '+json.dumps(v['rotation_coverage'])+'.','']
    if Path('trace_coverage.json').exists():
        coverage=json.loads(Path('trace_coverage.json').read_text())
        lines+=['High-confidence ADS-B taxi-proxy coverage: '+f"{100*coverage['high_confidence_share']:.3f}% of all departures. Groups with no usable observations remain missing; LightGBM handles these missing states.",'']
    if Path('existing_context_audit.json').exists():
        audit=json.loads(Path('existing_context_audit.json').read_text())
        lines+=['## Important audit finding in prior context exports','',
        f"Across **{audit['rows']:,}** supplied prior runway-context rows, ±5/10/15/30-minute counts **all equal full airport-day-runway group size minus one (100%)**. For {audit['nonzero_gap_comparisons']:,} nonzero gaps, exported gap / true UTC gap has median **{audit['gap_scale_median']:.9f}**. The prior builder divides microsecond integer timestamps by 1e9, compressing time by 1000; within-day windows consequently span the entire day.", '',
        f"The ±30/60/120-minute stand-area arrival counts are identical on **{100*audit['arrival_area_window_counts_identical_fraction']:.1f}%** of rows as well. Twenty airport/year examples in existing_context_audit_samples.csv show true ±5-minute runway counts of {audit['sample_pm5_real_min']}–{audit['sample_pm5_real_max']}, rather than the legacy full-day totals.", '',
        'This establishes an issue in the **supplied exports**, and does not prove that every internal F feature has the same implementation. F remains fixed. Corrected duplicates were not tested as new families, per the user’s instruction. Rescaling numeric gaps alone preserves split ordering in retrained tree models; repairing the window aggregation changes feature information and needs a separate integration test. No RMSE gain from this repair is claimed. See audit_existing_context.py and existing_context_audit.json.','']
    if len(q) and not q.qualifies.any():
        lines+=['No qualifying feature_table parquet was created. All 14 tested candidate tables, including the three ablations, remain saved with MVT_ID and features for both years.','']
    if Path('RUN_COMPLETE.json').exists():
        run=json.loads(Path('RUN_COMPLETE.json').read_text())
        lines+=['## Completion','',f"Completed {run['completed_utc']} in {run['elapsed_minutes']:.2f} minutes, within the 100-minute budget. {run['feature_families']} families + {run['ablations']} ablations, {run['fold_model_fits']} six-fold model fits including control. All {run['feature_table_rows']:,} departure IDs are retained in every candidate table. Measured validation peak process RSS: {run['validation_peak_RSS_GB']:.3f} GB. See RUN_COMPLETE.json and input_manifest.json.",'']
    lines+=['## Reproduce locally','',
    'Run with `<project_root>/.venv/bin/python` from this directory:','',
    '```sh','python build_features.py --families queue rotation ops banks nmstate trace_state trace_queue airline_queue service_history runway_sequence arrival_ground','python make_variants.py','python evaluate.py --families control queue rotation ops banks nmstate trace_state trace_queue airline_queue service_history runway_sequence arrival_ground banks_structure ops_airline queue_position --threads 4','python validate_results.py','python audit_existing_context.py','python evaluate.py --report-only','```','',
    'Evaluation resumes completed fold/OOF files. To rerun changed inputs/features/models, remove the corresponding partial_* and oof_correction_* files **in this output directory** before evaluation. Do not silently reuse checkpoints after changing features or settings. All scripts read fixed local paths listed in build_features.py.','']
    Path('REPORT.md').write_text('\n'.join(lines))
    blocks={name:pq.ParquetFile(path_for(name)).schema_arrow.names[1:] for name in names if name!='control'}
    Path('feature_blocks.json').write_text(json.dumps(blocks,indent=2))
    log('Updated REPORT.md')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--families',nargs='+',default=['control','queue','rotation','ops','banks','nmstate','trace_state','trace_queue','airline_queue','service_history','runway_sequence']);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--report-only',action='store_true');args=ap.parse_args()
    assert 1<=args.threads<=6
    pa.set_cpu_count(args.threads);pa.set_io_thread_count(args.threads)
    val=pd.read_parquet(VAL).reset_index(drop=True)
    assert val.MVT_ID.is_unique and len(val)==2085047
    assert np.all(((val.mo.to_numpy()-1)%6+1)==np.array([int(f.split('-')[0]) for f in val.fold]))
    if args.report_only:score(val);return
    for family in args.families:
        fit(family,val,args.threads)
        score(val)

if __name__=='__main__':main()

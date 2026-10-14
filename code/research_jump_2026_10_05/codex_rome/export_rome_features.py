#!/usr/bin/env python3
"""Export only a candidate meeting >2% total SSE gain and >=4/6 fold wins.
All eligible 2025 rows get original evaluated OOF probabilities; the 14 excluded
label rows get probabilities from models that also hold out their month pair.
2026 probabilities use all eligible 2025 training labels and no 2026 DEP labels.
"""
from pathlib import Path
import argparse,json
import numpy as np,pandas as pd
from evaluate_rome_features import prepare,add_te,handler_features,departure_handler_features,normal_train,fit_pair,sets,FOLDS,RP,add_nm_gates
import lightgbm as lgb

def enrich(x,months,need_dep):
    parts=[add_te(x,months,'Fl','f',True),add_te(x,months,'Op','o',True)]
    for key in ['tail','reg_country','hex_country']:parts.append(add_te(x,months,key,'te_'+key))
    parts.append(handler_features(x,months))
    if need_dep:parts.append(departure_handler_features(x,months))
    return add_nm_gates(pd.concat([x]+parts,axis=1))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',required=True);ap.add_argument('--prefix',required=True);ap.add_argument('--output',default='rome_validated_new_features.parquet');ap.add_argument('--with-baseline',action='store_true');args=ap.parse_args()
    name,suffix=args.model.rsplit('_',1);summary=pd.read_csv(args.prefix+'_feature_summary.csv')
    row=summary[(summary.model==args.model)&(summary.subset=='all')].iloc[0]
    assert row.gain_pct>2 and row.fold_wins>=4,'Export threshold not met'
    x,d,base=prepare();need_dep=name in ['dep_handler_peers','expanded_all'];allmonths=list(range(1,13))
    dd=enrich(x,allmonths,need_dep);extra=list(dict.fromkeys(sets(dd)[name]));basecols=base+[p+'_'+c for p in ['f','o'] for c in ['nmrate','cprate','n','delayed']];cols=list(dict.fromkeys(basecols+extra))
    tr=dd[dd.lbl].copy();rank=dd[dd.split.eq('rank')].copy()
    ntr=normal_train(tr,basecols,allmonths,'fullfit')
    pl,ps,ma,mb=fit_pair(tr,rank,cols,ntr)
    # Save locally inspectable full-fit models and the optional taxi prediction.
    models=Path('release_models')/name;models.mkdir(parents=True,exist_ok=True);ma.save_model(str(models/'copy_log.txt'));mb.save_model(str(models/'copy_sse_correction.txt'))
    normal=lgb.train(RP,lgb.Dataset(tr.loc[tr.cp.eq(0),basecols],tr.loc[tr.cp.eq(0),'y'].clip(upper=7200)),250)
    normal.save_model(str(models/'normal_taxi.txt'))
    out=dd[['MVT_ID','split']+extra].copy();out['probability_source']=np.where(out.split.eq('rank'),'fullfit_2025','oof_month_pair')
    foldmap={m:str(fold) for fold in FOLDS for m in fold};out['fold']=x.month.map(foldmap).where(out.split.eq('train'),'fullfit')
    out['validation_eligible']=x.lbl
    out['p_log_new']=np.nan;out['p_sse_new']=np.nan
    out.loc[rank.index,'p_log_new']=pl;out.loc[rank.index,'p_sse_new']=ps
    if args.with_baseline:
        _,pb,ba,bb=fit_pair(tr,rank,basecols,ntr)
        ba.save_model(str(models/'baseline_copy_log.txt'));bb.save_model(str(models/'baseline_copy_sse_correction.txt'))
        out['p_sse_baseline']=out.MVT_ID.map(d.set_index('MVT_ID').p_sse)
        out.loc[rank.index,'p_sse_baseline']=pb
    op=pd.read_parquet(args.prefix+'_stage2_oof_predictions.parquet').set_index('MVT_ID')
    for col,key in [('p_log_new',name+'_log'),('p_sse_new',name+'_sse')]:
        mask=out.MVT_ID.isin(op.index);out.loc[mask,col]=out.loc[mask,'MVT_ID'].map(op[key]).to_numpy()
    # Excluded +1-day labels were not scored; still provide label-free OOF p.
    excluded=x.split.eq('train')&~x.lbl
    for fold in FOLDS:
        em=excluded&x.month.isin(fold)
        if not em.any():continue
        months=[m for m in allmonths if m not in fold];zz=enrich(x,months,need_dep);tt=zz[zz.lbl&zz.month.isin(months)];ee=zz[em]
        nn=normal_train(tt,basecols,months,'_'.join(map(str,fold)));a,b,_,_=fit_pair(tt,ee,cols,nn)
        out.loc[ee.index,'p_log_new']=a;out.loc[ee.index,'p_sse_new']=b
        if args.with_baseline:
            _,pbase,_,_=fit_pair(tt,ee,basecols,nn)
            out.loc[ee.index,'p_sse_baseline']=pbase
    out['p_new']=out['p_'+suffix+'_new'];assert len(out)==187603 and not out.MVT_ID.duplicated().any();assert out.p_new.notna().all()
    if args.with_baseline:
        out['p_new_blend']=.5*out.p_sse_new+.5*out.p_sse_baseline
        assert out.p_new_blend.notna().all()
    assert out.p_new.between(0,1).all();assert not any(c in out for c in ['y','cp','BLOCK_TIME_UTC','TAXITIME_SEC'])
    out.to_parquet(args.output,index=False)
    audit={'model':args.model,'prefix':args.prefix,'rows':len(out),'train_rows':int(out.split.eq('train').sum()),'rank_rows':int(out.split.eq('rank').sum()),'eligible_oof_rows':len(op),'excluded_label_rows_also_given_oof_p':int(excluded.sum()),'gain_pct':float(row.gain_pct),'fold_wins':int(row.fold_wins),'features':extra,'includes_fixed_half_blend':args.with_baseline,'2026_departure_labels_used':False}
    Path(args.output).with_suffix('.audit.json').write_text(json.dumps(audit,indent=2))
    print('exported',out.shape,flush=True)
if __name__=='__main__':main()

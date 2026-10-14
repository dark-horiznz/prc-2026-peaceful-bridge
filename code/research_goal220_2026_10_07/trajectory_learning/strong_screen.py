"""Production-budget fresh matched ordinary heads with honest inner selection."""
import os
for task_env in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[task_env]='2'
from pathlib import Path
import numpy as np,pandas as pd,json,time,argparse,gc,mmap
from lightgbm import LGBMRegressor,early_stopping,log_evaluation
from cnn_screen import load,memory_guard,HERE,INDEX

CURRENT=HERE.parent/'data/frozen_validation'
COMPONENTS={tag:CURRENT/f'{tag}_component.parquet' for tag in ['E','F']}
HEADS={tag:CURRENT/f'{tag}_heads.parquet' for tag in ['E','F']}

def release_pages(array):
    if hasattr(array,'_mmap') and hasattr(array._mmap,'madvise'):
        array._mmap.madvise(mmap.MADV_DONTNEED)

def make_matrix(base,embedding,rows,candidate):
    width=base.shape[1]+(33 if candidate else 0)
    out=np.empty((len(rows),width),dtype='float32')
    # Avoid keeping both a full gathered control and its concatenated copy.
    for start in range(0,len(rows),20000):
        r=rows[start:start+20000];out[start:start+len(r),:base.shape[1]]=base[r]
        if candidate:out[start:start+len(r),base.shape[1]:]=embedding[r]
    release_pages(base)
    if candidate:release_pages(embedding)
    return out

def fit_pair(pair):
    _,m,v,loc,y,good,usable,_=load();P=json.loads((HERE/'strong_protocol.json').read_text());key='-'.join(map(str,pair))
    context=json.loads((HERE/'context_meta.json').read_text());columns=context['columns'];catidx=[columns.index(c) for c in context['categorical']]
    base=np.load(HERE/'context_train.npy',mmap_mode='r');outer=m.month.isin(pair).to_numpy();day=pd.to_datetime(m.day).dt.day.to_numpy()
    tr_inner=np.flatnonzero(good&~outer&(day<26));va_inner=np.flatnonzero(good&~outer&(day>=26));tr_all=np.flatnonzero(good&~outer);va_outer=np.flatnonzero(usable&outer)
    params=P['params'].copy();params.update(verbosity=-1,force_col_wise=True)
    decision_path=HERE/f'strong_inner_{key}.json'
    if decision_path.exists():decision=json.loads(decision_path.read_text())
    else:
        embedding=np.load(HERE/f'embedding_{key}_inner.npy',mmap_mode='r');best={};inner_predictions={}
        for name in ['control','candidate']:
            dst=HERE/f'strong_inner_prediction_{name}_{key}.npy';model_path=HERE/f'strong_inner_model_{name}_{key}.txt'
            if dst.exists() and model_path.exists():
                import lightgbm as lgb
                model=lgb.Booster(model_file=str(model_path));best[name]=model.current_iteration();inner_predictions[name]=np.load(dst);del model;continue
            t=time.monotonic();X=make_matrix(base,embedding,tr_inner,name=='candidate');Xv=make_matrix(base,embedding,va_inner,name=='candidate')
            print('STRONG_INNER',name,key,'train',len(tr_inner),'val',len(va_inner),'features',X.shape[1],flush=True)
            model=LGBMRegressor(**params);model.fit(X,y[tr_inner],eval_set=[(Xv,y[va_inner])],eval_metric='rmse',categorical_feature=catidx,callbacks=[early_stopping(P['early_stopping_rounds'],verbose=True),log_evaluation(100)])
            best[name]=model.best_iteration_;pred=model.predict(Xv,num_threads=2);np.save(dst,pred);inner_predictions[name]=pred;model.booster_.save_model(str(model_path))
            print('STRONG_INNER_DONE',name,key,'iterations',best[name],'seconds',round(time.monotonic()-t,1),'peak_GB',memory_guard(),flush=True)
            del model,X,Xv;gc.collect()
        alpha_scores=[]
        for alpha in P['inner_alpha_grid']:
            pred=inner_predictions['control']+alpha*(inner_predictions['candidate']-inner_predictions['control'])
            alpha_scores.append({'alpha':alpha,'mse':float(np.mean((y[va_inner]-pred)**2))})
        winner=min(alpha_scores,key=lambda d:d['mse']);decision={'outer_pair':pair,'best_iterations':best,'alpha_grid':alpha_scores,'alpha':winner['alpha'],'inner_train_rows':len(tr_inner),'inner_val_rows':len(va_inner),'fit_uses_saved_teacher':False,'outer_labels_used_for_selection':False,'clean_inner_CNN':True}
        decision_path.write_text(json.dumps(decision,indent=2));del embedding;gc.collect();print('STRONG_INNER_DECISION',json.dumps(decision),flush=True)
    embedding=np.load(HERE/f'embedding_{key}.npy',mmap_mode='r');preds={}
    for name in ['control','candidate']:
        dst=HERE/f'strong_outer_prediction_{name}_{key}.npy'
        if dst.exists():preds[name]=np.load(dst);continue
        t=time.monotonic();X=make_matrix(base,embedding,tr_all,name=='candidate');Xv=make_matrix(base,embedding,va_outer,name=='candidate');cfg=params.copy();cfg['n_estimators']=decision['best_iterations'][name]
        print('STRONG_OUTER',name,key,'train',len(tr_all),'val',len(va_outer),'trees',cfg['n_estimators'],flush=True)
        model=LGBMRegressor(**cfg);model.fit(X,y[tr_all],categorical_feature=catidx);preds[name]=model.predict(Xv,num_threads=2);np.save(dst,preds[name]);model.booster_.save_model(str(HERE/f'strong_outer_model_{name}_{key}.txt'))
        feats=columns+([f'trajectory_embedding_{j}' for j in range(32)]+['trajectory_cnn_pred'] if name=='candidate' else [])
        pd.DataFrame({'feature':feats,'gain':model.booster_.feature_importance('gain')}).sort_values('gain',ascending=False).to_csv(HERE/f'strong_importance_{name}_{key}.csv',index=False)
        print('STRONG_OUTER_DONE',name,key,'seconds',round(time.monotonic()-t,1),'peak_GB',memory_guard(),flush=True);del model,X,Xv;gc.collect()
    d=pd.DataFrame({'MVT_ID':m.MVT_ID.to_numpy()[va_outer],'control':preds['control'],'candidate':preds['candidate']});d.to_parquet(HERE/f'strong_covered_predictions_{key}.parquet',index=False)
    results={};all_records=[];direct_records=[];export=[]
    for tag in ['E','F']:
        full=pd.read_parquet(COMPONENTS[tag]);frame=full[full.mo.isin(pair)].copy().reset_index(drop=True)
        heads=pd.read_parquet(HEADS[tag],columns=['MVT_ID','p','n','override']).set_index('MVT_ID').reindex(frame.MVT_ID)
        ix=pd.Index(frame.MVT_ID).get_indexer(d.MVT_ID);assert np.all(ix>=0) and heads.p.notna().all()
        pred=frame.final.to_numpy(dtype='float64').copy();eligible=(heads.p.to_numpy()[ix]<=.05)&(heads.n.to_numpy()[ix]<=3000)&(pred[ix]<=3000)&~heads.override.astype(bool).to_numpy()[ix]
        delta=np.where(eligible,.2*decision['alpha']*(1-heads.p.to_numpy()[ix])*np.clip(d.candidate.to_numpy()-heads.n.to_numpy()[ix],-900,900),0)
        pred[ix]+=delta
        # Production validity: durations cannot be negative. This amendment
        # changes no model, selected alpha, or label-free confidence gate.
        floor_clipped_rows=int((pred<0).sum());pred=np.maximum(pred,0)
        np.save(HERE/f'strong_patched_{tag}_{key}.npy',pred)
        idx=pd.read_parquet(INDEX,columns=['MVT_ID','t','s']).set_index('MVT_ID').reindex(frame.MVT_ID);clock=idx.t.to_numpy()-frame.y.to_numpy()-idx.s.to_numpy();cp=(frame.apt=='LIRF').to_numpy()&(np.minimum.reduce([abs(clock),abs(clock-3600),abs(clock+3600)])<=6)
        ordinary=(frame.y.to_numpy()<=7200)&~cp
        for apt in ['ALL']+sorted(frame.apt.unique()):
            am=np.ones(len(frame),bool) if apt=='ALL' else frame.apt.to_numpy()==apt
            for pop,pm in [('all',np.ones(len(frame),bool)),('ordinary_noncopy',ordinary)]:
                mask=am&pm;err=(frame.y.to_numpy()[mask]-pred[mask])**2;ref=(frame.y.to_numpy()[mask]-frame.final.to_numpy()[mask])**2
                all_records.append({'component':tag,'fold':key,'airport':apt,'population':pop,'n':int(mask.sum()),'sse':float(err.sum()),'reference_sse':float(ref.sum()),'rmse':float(np.sqrt(err.mean())),'reference_rmse':float(np.sqrt(ref.mean())),'gain_reference_pct':float(100*(1-err.sum()/ref.sum()))})
        masks={'covered_ordinary':ordinary[ix],'eligible_ordinary':ordinary[ix]&eligible,'eligible_all':eligible}
        for label,mask in masks.items():
            z=frame.y.to_numpy()[ix][mask];rec={'component':tag,'fold':key,'population':label,'rows':int(mask.sum())}
            for name,pp in [('control',d.control.to_numpy()),('candidate',d.candidate.to_numpy()),('saved_normal',heads.n.to_numpy()[ix]),('saved_component',frame.final.to_numpy()[ix])]:rec[name+'_rmse']=float(np.sqrt(np.mean((z-pp[mask])**2)));rec[name+'_sse']=float(np.sum((z-pp[mask])**2))
            direct_records.append(rec)
        err=(frame.y.to_numpy()-frame.final.to_numpy())**2;changing=np.zeros(len(frame),bool);changing[ix]=eligible
        results[tag]={'outer_rows':len(frame),'eligible_rows':int(eligible.sum()),'eligible_error_share_pct':float(100*err[changing].sum()/err.sum()),'ordinary_eligible_error_share_pct':float(100*err[changing&ordinary].sum()/err.sum()),'alpha':decision['alpha'],'baseline_and_holes_preserved':True,'production_nonnegative_floor':True,'floor_clipped_rows':floor_clipped_rows,'cpu_peak_GB':memory_guard()}
        e=frame[['MVT_ID','y','apt','mo']].copy();e['component']=tag;e['candidate_component']=pred;e['baseline_component']=frame.final;e['delta']=pred-frame.final.to_numpy();export.append(e)
    pd.DataFrame(all_records).to_csv(HERE/f'strong_scores_{key}.csv',index=False);pd.DataFrame(direct_records).to_csv(HERE/f'strong_direct_scores_{key}.csv',index=False);pd.concat(export).to_parquet(HERE/f'strong_component_predictions_{key}.parquet',index=False)
    (HERE/f'strong_summary_{key}.json').write_text(json.dumps({'outer_pair':pair,'inner_decision':decision,'components':results,'full_public_system':False},indent=2));print('STRONG_SCORES',key,json.dumps(results),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--pair',default='1,7');args=a.parse_args();fit_pair([int(t) for t in args.pair.split(',')])

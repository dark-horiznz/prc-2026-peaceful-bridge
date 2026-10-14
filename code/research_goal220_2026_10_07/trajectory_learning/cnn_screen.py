"""Fresh outer-month clean CNN representation and matched current-feature controls.

No saved teacher prediction enters fitting. CNN sees only raw aircraft points
and airport identity. LightGBM uses identical training rows and fit parameters.
"""
import os
for task_env in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[task_env]='2'
os.environ.setdefault('PYTORCH_MPS_HIGH_WATERMARK_RATIO','0.45')
os.environ.setdefault('PYTORCH_MPS_LOW_WATERMARK_RATIO','0.35')
from pathlib import Path
import numpy as np,pandas as pd,json,time,argparse,gc,resource
HERE=Path(__file__).resolve().parent
VAL=HERE.parent/'data/frozen_validation/F_component.parquet'
INDEX=HERE.parents[1]/'research_brainstorm_2026_10_07/codex_regime/departure_index.parquet'

def load():
    protocol=json.loads((HERE/'protocol.json').read_text());m=pd.read_parquet(HERE/'matches_train.parquet')
    v=pd.read_parquet(VAL);ids=pd.Index(v.MVT_ID);loc=ids.get_indexer(m.MVT_ID);assert np.all(loc>=0)
    y=v.y.to_numpy()[loc];idx=pd.read_parquet(INDEX,columns=['MVT_ID','s']).set_index('MVT_ID').reindex(m.MVT_ID)
    delta=m.mvt_ts.to_numpy()-y-idx.s.to_numpy()
    cp=(m.apt=='LIRF').to_numpy()&(np.minimum.reduce([abs(delta),abs(delta-3600),abs(delta+3600)])<=6)
    counts=np.load(HERE/'point_counts_train.npy',mmap_mode='r');usable=(counts[:,0]>=12)&(counts[:,1]>=4)
    good=(y<=7200)&~cp&usable
    h=pd.util.hash_pandas_object(m.MVT_ID,index=False).to_numpy(dtype='uint64')
    return protocol,m,v,loc,y,good,usable,h

def sample(mask,h,maxrows):
    rows=np.flatnonzero(mask)
    if len(rows)>maxrows:rows=rows[np.argpartition(h[rows],maxrows-1)[:maxrows]]
    return np.sort(rows)

def memory_guard():
    # ru_maxrss on macOS is bytes. This is a peak CPU-memory guard; MPS is
    # checked separately. A later process releases the mapped sequence pages.
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak>8_000_000_000:raise MemoryError(f'CPU peak crossed allocated8GB guard: {peak}')
    return round(peak/1e9,3)

def make_model():
    import torch
    from torch import nn
    class TrajectoryCNN(nn.Module):
        def __init__(self):
            super().__init__();self.apt=nn.Embedding(10,8)
            centers=np.concatenate([np.arange(-7050,-3600,300),np.arange(-3562.5,-1800,75),np.arange(-1785,0,30)])
            widths=np.concatenate([np.full(12,300),np.full(24,75),np.full(60,30)])
            self.register_buffer('time_channels',torch.tensor(np.stack([centers/7200,widths/300]).astype('float32')))
            self.conv=nn.Sequential(nn.Conv1d(12,16,5,padding=2),nn.GELU(),nn.Conv1d(16,32,5,padding=4,dilation=2),nn.GELU(),nn.Conv1d(32,32,3,padding=4,dilation=4),nn.GELU(),nn.AdaptiveAvgPool1d(12))
            self.encoder=nn.Sequential(nn.Linear(384+8,64),nn.GELU(),nn.Dropout(.1),nn.Linear(64,32),nn.GELU())
            self.head=nn.Linear(32,1)
        def forward(self,x,apt):
            t=self.time_channels.unsqueeze(0).expand(len(x),-1,-1)
            z=self.conv(torch.cat([x,t],dim=1)).flatten(1)
            emb=self.encoder(torch.cat([z,self.apt(apt)],dim=1));pred=self.head(emb).squeeze(1)
            return pred,emb
    return TrajectoryCNN()

def cnn_stage(pair,inner_only=False):
    import torch
    torch.set_num_threads(2);assert torch.backends.mps.is_available(),'MPS requires allocated escalated invocation.'
    protocol,m,v,loc,y,good,usable,h=load();cfg=protocol['cnn'];key='-'.join(map(str,pair));device=torch.device('mps')
    seq=np.load(HERE/'sequences_train.npy',mmap_mode='r');apt=pd.Categorical(m.apt,categories=sorted(m.apt.unique())).codes.astype('int64')
    outer=~m.month.isin(pair).to_numpy();day=pd.to_datetime(m.day).dt.day.to_numpy()
    inner_train=sample(good&outer&(day<26),h,cfg['maximum_train_rows'])
    inner_val=sample(good&outer&(day>=26),h,60000)
    alltrain=sample(good&outer,h,cfg['maximum_train_rows'])
    print('CNN',key,'inner_train',len(inner_train),'inner_val',len(inner_val),'refit',len(alltrain),flush=True)
    rng=np.random.default_rng(cfg['seed']);batch=cfg['batch_size'];log=[]
    def reset():
        torch.manual_seed(cfg['seed']);model=make_model().to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        return model,opt
    def tensors(rows):
        a=torch.from_numpy(np.asarray(seq[rows],dtype='float32')).to(device)
        b=torch.from_numpy(apt[rows]).to(device)
        return a,b
    def epoch_fit(model,opt,rows):
        model.train();order=rng.permutation(rows);sse=0;n=0
        for start in range(0,len(order),batch):
            r=order[start:start+batch];x,a=tensors(r);target=torch.from_numpy((y[r]/600).astype('float32')).to(device)
            opt.zero_grad(set_to_none=True);p,_=model(x,a);loss=((p-target)**2).mean();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step();sse+=float(loss.detach().cpu())*len(r);n+=len(r)
        return (sse/n)**.5*600
    def eval_mse(model,rows):
        model.eval();sse=0;n=0
        with torch.no_grad():
            for start in range(0,len(rows),batch):
                r=rows[start:start+batch];x,a=tensors(r);p,_=model(x,a)
                pred=np.clip(p.cpu().numpy()*600,0,7200);sse+=float(np.sum((y[r]-pred)**2));n+=len(r)
        return sse/n
    if inner_only:
        best_epoch=json.loads((HERE/f'cnn_inner_{key}.json').read_text())['best_epoch']
        alltrain=inner_train
    else:
        model,opt=reset();best_epoch=1;best_mse=np.inf
        for e in range(1,cfg['max_epochs']+1):
            t=time.monotonic();train_rmse=epoch_fit(model,opt,inner_train);mse=eval_mse(model,inner_val)
            if mse<best_mse:best_mse=mse;best_epoch=e
            gpu_bytes=torch.mps.current_allocated_memory();assert gpu_bytes<8_000_000_000
            record={'epoch':e,'train_rmse':train_rmse,'inner_rmse':mse**.5,'seconds':time.monotonic()-t,'cpu_peak_GB':memory_guard(),'mps_GB':gpu_bytes/1e9}
            log.append(record);print('INNER',key,json.dumps(record),flush=True)
            (HERE/f'cnn_inner_{key}.json').write_text(json.dumps({'outer_pair':pair,'history':log,'best_epoch':best_epoch,'heldout_labels_used':False},indent=2))
        del model,opt;gc.collect();torch.mps.empty_cache()
    rng=np.random.default_rng(cfg['seed']);model,opt=reset()
    for e in range(1,best_epoch+1):
        t=time.monotonic();rmse=epoch_fit(model,opt,alltrain)
        print('REFIT',key,e,'train_rmse',round(rmse,3),'seconds',round(time.monotonic()-t,1),flush=True)
    suffix=f'{key}_inner' if inner_only else key
    torch.save({'state':model.cpu().state_dict(),'epoch':best_epoch,'outer_pair':pair,'airport_order':sorted(m.apt.unique()),'inner_only':inner_only},HERE/f'cnn_model_{suffix}.pt')
    model=model.to(device);model.eval();out=np.lib.format.open_memmap(HERE/f'embedding_{suffix}.npy',mode='w+',dtype='float32',shape=(len(m),33))
    covered=np.flatnonzero(usable&outer) if inner_only else np.flatnonzero(usable)
    with torch.no_grad():
        for start in range(0,len(covered),1024):
            r=covered[start:start+1024];x,a=tensors(r);p,emb=model(x,a)
            out[r,:32]=emb.cpu().numpy();out[r,32]=np.clip(p.cpu().numpy()*600,0,7200)
    out.flush();record={'outer_pair':pair,'inner_selected_epoch':best_epoch,'encoded_rows':len(covered),'cnn_train_rows':len(alltrain),'inner_only':inner_only,'ordinary_training_only':True,'saved_teacher_used':False,'cpu_peak_GB':memory_guard()}
    (HERE/f'cnn_summary_{suffix}.json').write_text(json.dumps(record,indent=2));print('ENCODED',suffix,json.dumps(record),flush=True)

def lgb_stage(pair):
    from lightgbm import LGBMRegressor
    protocol,m,v,loc,y,good,usable,h=load();key='-'.join(map(str,pair));cfg=protocol['fresh_lgbm'].copy();limit=cfg.pop('maximum_train_rows')
    cfg.update(verbosity=-1,force_col_wise=True)
    ctxmeta=json.loads((HERE/'context_meta.json').read_text());columns=ctxmeta['columns'];catidx=[columns.index(c) for c in ctxmeta['categorical']]
    base=np.load(HERE/'context_train.npy',mmap_mode='r');embed=np.load(HERE/f'embedding_{key}.npy',mmap_mode='r')
    va=m.month.isin(pair).to_numpy()&usable;tr=sample(good&~m.month.isin(pair).to_numpy(),h,limit);vr=np.flatnonzero(va)
    assert np.intersect1d(tr,vr).size==0
    preds={}
    for name in ['control','candidate']:
        dst=HERE/f'fresh_prediction_{name}_{key}.npy'
        if dst.exists():preds[name]=np.load(dst);continue
        t=time.monotonic();X=np.array(base[tr],dtype='float32');Xv=np.array(base[vr],dtype='float32');feats=columns
        if name=='candidate':
            X=np.concatenate([X,np.asarray(embed[tr])],axis=1);Xv=np.concatenate([Xv,np.asarray(embed[vr])],axis=1)
            feats=columns+[f'trajectory_embedding_{i}' for i in range(32)]+['trajectory_cnn_pred']
        print('LGB',name,key,'train',len(tr),'validation',len(vr),'features',X.shape[1],flush=True)
        model=LGBMRegressor(**cfg);model.fit(X,y[tr],categorical_feature=catidx)
        p=model.predict(Xv,num_threads=2);np.save(dst,p);preds[name]=p
        model.booster_.save_model(str(HERE/f'lgb_model_{name}_{key}.txt'))
        pd.DataFrame({'feature':feats,'gain':model.booster_.feature_importance('gain')}).sort_values('gain',ascending=False).to_csv(HERE/f'importance_{name}_{key}.csv',index=False)
        print('LGB_DONE',name,key,'seconds',round(time.monotonic()-t,1),'peak_GB',memory_guard(),flush=True)
        del model,X,Xv;gc.collect()
    outer=v.mo.isin(pair).to_numpy();all_rows=np.flatnonzero(outer);lookup=np.full(len(v),-1,dtype='int32');lookup[all_rows]=np.arange(len(all_rows),dtype='int32')
    p=v.final.to_numpy()[outer].copy();delta=np.clip(preds['candidate']-preds['control'],-900,900)
    # Confidence uses predictions/visible airport only, never validation labels.
    patch_allowed=(v.final.to_numpy()[loc[vr]]<=3000)&(m.apt.to_numpy()[vr]!='LIRF')
    delta=np.where(patch_allowed,delta,0)
    positions=lookup[loc[vr]];assert np.all(positions>=0);p[positions]+=.5*delta
    np.save(HERE/f'patched_prediction_{key}.npy',p)
    detail=pd.DataFrame({'MVT_ID':m.MVT_ID.to_numpy()[vr],'candidate':preds['candidate'],'control':preds['control'],'patch_delta':.5*delta})
    detail.to_parquet(HERE/f'covered_predictions_{key}.parquet',index=False)
    idx=pd.read_parquet(INDEX,columns=['MVT_ID','t','s']).set_index('MVT_ID').reindex(v.MVT_ID)
    d=idx.t.to_numpy()-v.y.to_numpy()-idx.s.to_numpy();cp=(v.apt=='LIRF').to_numpy()&(np.minimum.reduce([abs(d),abs(d-3600),abs(d+3600)])<=6)
    records=[]
    for apt in ['ALL']+sorted(v.apt.unique()):
        am=np.ones(len(all_rows),bool) if apt=='ALL' else v.apt.to_numpy()[outer]==apt
        for pop,pm in [('all',np.ones(len(all_rows),bool)),('ordinary',v.y.to_numpy()[outer]<=7200),('ordinary_noncopy',(v.y.to_numpy()[outer]<=7200)&~cp[outer])]:
            mask=am&pm;err=(v.y.to_numpy()[outer][mask]-p[mask])**2;berr=(v.y.to_numpy()[outer][mask]-v.final.to_numpy()[outer][mask])**2
            records.append({'fold':key,'airport':apt,'population':pop,'n':int(mask.sum()),'sse':float(err.sum()),'reference_sse':float(berr.sum()),'rmse':float(np.sqrt(err.mean())),'reference_rmse':float(np.sqrt(berr.mean())),'gain_reference_pct':float(100*(1-err.sum()/berr.sum()))})
    pd.DataFrame(records).to_csv(HERE/f'scores_{key}.csv',index=False)
    covered_good=(y[vr]<=7200)&good[vr]
    direct={name:{'all_rmse':float(np.sqrt(np.mean((y[vr]-z)**2))),'ordinary_noncopy_rmse':float(np.sqrt(np.mean((y[vr][covered_good]-z[covered_good])**2))),'ordinary_noncopy_sse':float(np.sum((y[vr][covered_good]-z[covered_good])**2))} for name,z in preds.items()}
    summary={'fold':key,'all_outer_rows':len(all_rows),'usable_trajectory_rows':len(vr),'patched_rows':int(patch_allowed.sum()),'fresh_train_rows':len(tr),'direct_covered_metrics':direct,'patch_delta_mean':float(np.mean(.5*delta)),'patch_delta_p10_p50_p90':np.quantile(.5*delta,[.1,.5,.9]).tolist(),'saved_teacher_used':False,'full_v28_production_system':False,'cpu_peak_GB':memory_guard()}
    (HERE/f'summary_{key}.json').write_text(json.dumps(summary,indent=2));print('SCORES',key,json.dumps(summary),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=['cnn','cnn_inner','lgb'],required=True);a.add_argument('--pair',default='1,7');args=a.parse_args();pair=[int(x) for x in args.pair.split(',')]
    if args.stage in ['cnn','cnn_inner']:cnn_stage(pair,inner_only=args.stage=='cnn_inner')
    else:lgb_stage(pair)

from exp import *
from sklearn.metrics import roc_auc_score, log_loss
X=load_X()
allf=[c for c in X.columns if c not in META+['mo','fill']]
X['is_fill']=((X.y-X.g_SCHED).abs()<=10).astype(float)
tr_all=X[X.split=='train']
HO=[int(a) for a in sys.argv[1].split(',')] if len(sys.argv)>1 else [1,7]
SUB=0.5
rows=[]
for h in HO:
    tr=tr_all[tr_all.mo!=h].sample(frac=SUB,random_state=0); va=tr_all[tr_all.mo==h]
    t0=time.time()
    # classifier
    pc=dict(BASE_PARAMS,objective='binary',learning_rate=0.05,num_leaves=127,min_data_in_leaf=200)
    mc,pf=fit_predict(tr[allf],tr.is_fill.values,va[allf],pc,500,CATS)
    print(f' h{h} fill AUC {roc_auc_score(va.is_fill,pf):.4f} LL {log_loss(va.is_fill,pf):.4f} base {log_loss(va.is_fill,np.full(len(va),tr.is_fill.mean())):.4f} ({time.time()-t0:.0f}s)',flush=True)
    # normal regressor on non-fill rows
    nf=tr[tr.is_fill==0]
    mn,pn=fit_predict(nf[allf],nf.y.clip(0,4000).values,va[allf],BASE_PARAMS,600,CATS)
    # direct regressors with different clips
    md,pd4=fit_predict(tr[allf],tr.y.clip(0,4000).values,va[allf],BASE_PARAMS,600,CATS)
    o=va[['MVT_ID','y','apt','mo','aobt_missing','g_AOBT','g_SCHED','is_fill']].copy()
    o['p_fill']=pf; o['normal']=pn; o['direct4k']=pd4
    o['mix']=pf*o.g_SCHED+(1-pf)*pn
    rows.append(o); print(f' h{h} done {time.time()-t0:.0f}s',flush=True)
o=pd.concat(rows); o.to_parquet(f'oof_mix_{"_".join(map(str,HO))}.parquet')
for c in ['direct4k','normal','mix']:
    print(c, json.dumps({k:round(v,2) for k,v in report(o,o[c].values).items()}))

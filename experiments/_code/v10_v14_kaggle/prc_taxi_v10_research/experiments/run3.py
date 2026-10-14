from exp import *
from sklearn.metrics import roc_auc_score, log_loss
X=load_X()
allf=[c for c in X.columns if c not in META+['mo','fill']]
X['is_fill']=((X.y-X.g_SCHED).abs()<=10).astype(float)
tr_all=X[X.split=='train']
HO=[int(a) for a in sys.argv[1].split(',')]
rows=[]
P=dict(BASE_PARAMS,learning_rate=0.05)
for h in HO:
    tr=tr_all[tr_all.mo!=h]; va=tr_all[tr_all.mo==h]
    t0=time.time()
    pc=dict(BASE_PARAMS,objective='binary',learning_rate=0.05,num_leaves=127,min_data_in_leaf=200)
    mc,pf=fit_predict(tr[allf],tr.is_fill.values,va[allf],pc,600,CATS)
    print(f' h{h} fill AUC {roc_auc_score(va.is_fill,pf):.4f} ({time.time()-t0:.0f}s)',flush=True)
    o=va[['MVT_ID','y','apt','mo','aobt_missing','g_AOBT','g_SCHED','is_fill']].copy(); o['p_fill']=pf
    nf=tr[tr.is_fill==0]
    for clip in [4000,7200]:
        mn,pn=fit_predict(nf[allf],nf.y.clip(0,clip).values,va[allf],P,1500,CATS)
        o[f'normal{clip}']=pn; o[f'mix{clip}']=pf*o.g_SCHED+(1-pf)*pn
        print(f' h{h} normal{clip} done ({time.time()-t0:.0f}s) mix rmse finite {np.sqrt(((o.y-o[f"mix{clip}"])[o.aobt_missing==0]**2).mean()):.2f}',flush=True)
    # residual formulation for finite rows: target y - g_AOBT, clipped
    f_tr=nf[nf.aobt_missing==0]
    mr,pr=fit_predict(f_tr[allf],(f_tr.y.clip(0,7200)-f_tr.g_AOBT).clip(-3000,3000).values,va[allf],P,1500,CATS)
    o['normal_resid']=np.where(va.aobt_missing.values==0,va.g_AOBT.values+pr,o['normal7200'].values)
    o['mix_resid']=pf*o.g_SCHED+(1-pf)*o.normal_resid
    o['mix_blend']=pf*o.g_SCHED+(1-pf)*(0.5*o.normal_resid+0.5*o.normal7200)
    rows.append(o); print(f' h{h} done {time.time()-t0:.0f}s',flush=True)
    o.to_parquet(f'oof_full_{h}.parquet')
o=pd.concat(rows)
for c in ['mix4000','mix7200','mix_resid','mix_blend']:
    print(c, json.dumps({k:round(v,2) for k,v in report(o,o[c].values).items()}),flush=True)

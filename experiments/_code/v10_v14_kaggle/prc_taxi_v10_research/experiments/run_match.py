from exp import *
from sklearn.metrics import roc_auc_score
X=load_X()
allf=[c for c in X.columns if c not in META+['mo','fill']]
tr_all=X[X.split=='train'].copy()
r=(tr_all.y-tr_all.g_AOBT).abs()
fill=((tr_all.y-tr_all.g_SCHED).abs()<=10)
match=(r<=6)&~fill
tr_all['cls']=np.select([fill,match],[1,2],0)
print("class shares", tr_all.cls.value_counts(normalize=True).round(4).to_dict())
print("match share by apt (finite)", tr_all[tr_all.aobt_missing==0].groupby('apt').cls.apply(lambda s:(s==2).mean()).round(3).to_dict(), flush=True)
rows=[]
P=dict(BASE_PARAMS,learning_rate=0.06)
for h in [1,7]:
    t0=time.time()
    tr=tr_all[tr_all.mo!=h].sample(frac=0.4,random_state=0); va=tr_all[tr_all.mo==h]
    pc=dict(BASE_PARAMS,objective='multiclass',num_class=3,learning_rate=0.06,num_leaves=127,min_data_in_leaf=200)
    mc,pp=fit_predict(tr[allf],tr.cls.values,va[allf],pc,400,CATS)
    print(f' h{h} 3-class done {time.time()-t0:.0f}s  AUC match {roc_auc_score(va.cls==2,pp[:,2]):.4f} AUC fill {roc_auc_score(va.cls==1,pp[:,1]):.4f}',flush=True)
    pb=dict(BASE_PARAMS,objective='binary',learning_rate=0.06,num_leaves=127,min_data_in_leaf=200)
    mb,pf=fit_predict(tr[allf],(tr.cls==1).values.astype(float),va[allf],pb,400,CATS)
    nf=tr[tr.cls!=1]; mA,nA=fit_predict(nf[allf],nf.y.clip(0,7200).values,va[allf],P,800,CATS)
    no=tr[tr.cls==0]; mB,nB=fit_predict(no[allf],no.y.clip(0,7200).values,va[allf],P,800,CATS)
    o=va[['MVT_ID','y','apt','mo','aobt_missing','g_AOBT','g_SCHED','cls']].copy()
    gaf=np.where(np.isfinite(o.g_AOBT),o.g_AOBT,nB)
    o['A']=pf*o.g_SCHED+(1-pf)*nA
    o['B']=pp[:,1]*o.g_SCHED+pp[:,2]*gaf+pp[:,0]*nB
    o['p_match']=pp[:,2]; o['p_fill3']=pp[:,1]
    rows.append(o); print(f' h{h} done {time.time()-t0:.0f}s',flush=True)
o=pd.concat(rows); o.to_parquet('oof_match.parquet')
for c in ['A','B']:
    e=(o.y-o[c])**2; s=np.sort(e.values)[::-1]; fin=o.aobt_missing==0
    print(c, json.dumps({'all':round(float(np.sqrt(e.mean())),2),'finite':round(float(np.sqrt(e[fin].mean())),2),'excl_top10':round(float(np.sqrt(s[10:].sum()/len(e))),2),
       'finite_y<=7200':round(float(np.sqrt(e[fin&(o.y<=7200)].mean())),2)}))
    print('   by apt finite', o[fin].assign(e=e[fin]).groupby('apt').e.mean().pow(.5).round(1).to_dict())

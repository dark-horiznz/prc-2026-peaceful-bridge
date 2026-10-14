from exp import *
from load import load_all
from sklearn.metrics import roc_auc_score, log_loss
X=load_X()
df=load_all()
df['apt']=np.where(df.PHASE=='DEP',df.ADEP.astype(str),df.ADES.astype(str))
df['al']=df.FLIGHT.astype(object).where(df.FLIGHT.notna(),'NA').str[:3]
df['day']=df.MVT_TIME_UTC.dt.floor('D'); df['per']=df.MVT_TIME_UTC.dt.year*100+df.MVT_TIME_UTC.dt.month
df['fill']=((df.BLOCK_TIME_UTC-df.SCHED_TIME_UTC).dt.total_seconds().abs()<=6).astype(float)
arr=df[df.PHASE=='ARR']
dep=df[df.PHASE=='DEP'][['MVT_ID','apt','al','day','per']]
for keys,name in [(['apt','al','day'],'af_al_day'),(['apt','day'],'af_apt_day'),(['apt','al','per'],'af_al_month')]:
    g=arr.groupby(keys).fill.agg(['mean','size']).rename(columns={'mean':name,'size':name+'_n'}).reset_index()
    dep=dep.merge(g,on=keys,how='left')
dep=dep.set_index('MVT_ID').loc[X.MVT_ID]
NEW=['af_al_day','af_al_day_n','af_apt_day','af_al_month','af_al_month_n']
for c in NEW: X[c]=dep[c].values.astype('float32')
allf=[c for c in X.columns if c not in META+['mo','fill']+NEW]
X['is_fill']=((X.y-X.g_SCHED).abs()<=10).astype(float)
tr_all=X[X.split=='train']
pc=dict(BASE_PARAMS,objective='binary',learning_rate=0.05,num_leaves=127,min_data_in_leaf=200)
outs=[]
for h in [1,7]:
    t0=time.time()
    tr=tr_all[tr_all.mo!=h]; va=tr_all[tr_all.mo==h]
    m,p=fit_predict(tr[allf+NEW],tr.is_fill.values,va[allf+NEW],pc,600,CATS)
    o=pd.read_parquet(f'oof_full_{h}.parquet').set_index('MVT_ID').loc[va.MVT_ID].reset_index()
    o['p_new']=p
    L=(va.apt=='LIRF').values
    print(f'h{h}: AUC old {roc_auc_score(o.is_fill,o.p_fill):.4f} new {roc_auc_score(o.is_fill,p):.4f} | LL old {log_loss(o.is_fill,o.p_fill):.4f} new {log_loss(o.is_fill,p):.4f} | Rome LL old {log_loss(o.is_fill[L],o.p_fill[L]):.4f} new {log_loss(o.is_fill[L],p[L]):.4f} ({time.time()-t0:.0f}s)',flush=True)
    outs.append(o)
o=pd.concat(outs); o.to_parquet('oof_arrfill.parquet')
lb=pd.read_parquet('lirf_best_lomo.parquet'); isL=o.MVT_ID.isin(lb.MVT_ID).values
gs=o.g_SCHED.values; ga=o.g_AOBT.values
ok=(ga>0)&(ga<=3600)&(o.aobt_missing.values==0)
nb=np.where(ok,0.5*o.normal_resid.values+0.5*o.normal7200.values,o.normal7200.values)
for nm,pf in [('old detector',o.p_fill.values),('+ arrival copy signals',o.p_new.values)]:
    pr=np.where(isL&(gs>14000),gs,pf*gs+(1-pf)*nb)
    e=(o.y.values-pr)**2; s=np.sort(e)[::-1]; fin=o.aobt_missing.values==0; lir=(o.apt=='LIRF').values
    print(f"{nm:26s} all {np.sqrt(e.mean()):.2f} finite {np.sqrt(e[fin].mean()):.2f} excl-top10 {np.sqrt(s[10:].sum()/len(e)):.2f} Rome {np.sqrt(e[lir].mean()):.1f} Rome-noAOBT SSE {e[isL].sum()/1e9:.2f}bn Jan {np.sqrt(e[o.mo.values==1].mean()):.2f} Jul {np.sqrt(e[o.mo.values==7].mean()):.2f}")

import pandas as pd, numpy as np
pd.set_option('display.width',220)
A=pd.read_parquet("<scratch>")
A['apt']=np.where(A.PHASE=='DEP',A.ADEP.astype(str),A.ADES.astype(str))
d=A[(A.PHASE=='DEP')&(A.apt=='LIRF')].copy()
d['D']=(d.MVT_TIME_UTC-d.SCHED_TIME_UTC).dt.total_seconds(); d['y']=d.TAXITIME_SEC
loc=lambda s: s.dt.tz_localize('UTC').dt.tz_convert('Europe/Rome')
est=d.MVT_TIME_UTC-pd.Timedelta(minutes=17)
d['cross']=(loc(est).dt.normalize().dt.tz_localize(None)-loc(d.SCHED_TIME_UTC).dt.normalize().dt.tz_localize(None)).dt.days.clip(0,1)
d['nm_missing']=d.AOBT_3_f.isna()
d['cls']=np.select([(d.y-d.D).abs()<=10,(d.y>80000)&(d.y<92000),d.y<=7200],['echo','p24','norm'],'other')
tr=d[(d.split=='train')&d.nm_missing&(d.D>14400)].reset_index(drop=True)
rk=d[(d.split=='rank')&d.nm_missing&(d.D>14400)].reset_index(drop=True)
print("train cell",len(tr),tr.cls.value_counts().to_dict()," | rank cell",len(rk))
NORM=1200.0; P24=86400+1150.0
bins=[14400,20000,30000,50000,1e9]
tr['b']=pd.cut(tr.D,bins,labels=False); rk['b']=pd.cut(rk.D,bins,labels=False)
def band_pred(train_df,row,use_cross,alpha=1.0):
    m=(train_df.b==row.b)
    if use_cross: m&=(train_df.cross==row.cross)
    g=train_df[m]; n=len(g)
    # Dirichlet smoothing toward pooled prior for the band-group
    cnt={c:(g.cls==c).sum() for c in ['echo','p24','norm','other']}
    pri={'echo':0.7,'p24':0.1,'norm':0.2,'other':0.0}
    tot=n+alpha*3
    pe=(cnt['echo']+alpha*pri['echo']*3)/tot; pp=(cnt['p24']+alpha*pri['p24']*3)/tot; pn=(cnt['norm']+alpha*pri['norm']*3)/tot
    s=pe+pp+pn
    return (pe*row.D+pp*P24+pn*NORM)/s
res={}
for name,use_cross,alpha in [('R0 all-in D',None,None),('R1 band hedge',False,1.0),('R2 band x date-cross',True,1.0),('R2b band x cross a=3',True,3.0)]:
    se=[]
    for i,row in tr.iterrows():
        if use_cross is None: p=row.D
        else:
            p=band_pred(tr.drop(i),row,use_cross,alpha)
        se.append((row.y-p)**2)
    se=np.array(se)
    res[name]=se
    print(f"{name:24s} LOO SSE={se.sum():.3e}  mean={se.mean():.3e}  (per-row RMSE {np.sqrt(se.mean()):,.0f})")
base=res['R0 all-in D'].sum()
for k,v in res.items(): print(f"  {k:24s} change vs all-in: {100*(v.sum()/base-1):+.1f}%")
# bootstrap on rows for CI of the SSE ratio
rng=np.random.default_rng(0)
for k in ['R1 band hedge','R2 band x date-cross']:
    r=[]
    for _ in range(2000):
        ix=rng.integers(0,len(tr),len(tr)); r.append(res[k][ix].sum()/res['R0 all-in D'][ix].sum())
    print(f"{k}: SSE ratio vs all-in, 95% bootstrap CI [{np.quantile(r,.025):.2f},{np.quantile(r,.975):.2f}]  P(better)={np.mean(np.array(r)<1):.2f}")
# apply to rank cell: expected SSE under empirical class probabilities (fit on all train)
print("\nRANK cell (n=%d) predictions under R2 (fit on all train):"%len(rk))
rk['pred_R2']=[band_pred(tr,row,True,1.0) for _,row in rk.iterrows()]
rk['pred_R0']=rk.D
print(rk.sort_values('D',ascending=False)[['MVT_ID','FLIGHT','D','cross','pred_R0','pred_R2']].head(16).round(0).to_string(index=False))
rk.to_csv("lirf_rank_cell_preds.csv",index=False)
print("rows where R2 differs from D by >1000s:",int(((rk.pred_R2-rk.D).abs()>1000).sum()))

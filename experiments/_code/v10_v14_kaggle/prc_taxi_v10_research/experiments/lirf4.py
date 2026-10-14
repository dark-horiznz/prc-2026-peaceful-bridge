exec(open('lirf.py').read().split("from sklearn.metrics")[0])
# day-level disruption features for LIRF (label-free, from all LIRF departures)
LA=d[d.apt=='LIRF'].copy(); LA['day']=LA.MVT_TIME_UTC.dt.floor('D')
dayf=LA.groupby('day').agg(day_n=('gs','size'),day_del1h=('gs',lambda s:(s>3600).mean()),day_miss=('miss','mean'),day_gs_med=('gs','median'))
L['day']=L.MVT_TIME_UTC.dt.floor('D')
F=F.join(L[['day']]).merge(dayf,left_on='day',right_index=True,how='left').drop(columns='day')
F.index=L.index
F['mcos']=np.cos(2*np.pi*L.mo/12); F['msin']=np.sin(2*np.pi*L.mo/12)
Lt=L[tr].copy(); Ft=F[tr]; y=Lt.y.values; gs=Lt.gs.values; dd=Ft.ddays.values; mo=Lt.mo.values
Lt['shift']=((Lt.fill==0)&(Lt.y>80000)).astype(int)
from sklearn.metrics import log_loss
pc=dict(n_estimators=200,learning_rate=0.03,num_leaves=7,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
sets={'small':['gs','lgs','fpat','sp','rwy','ddays','s_hour','t_hour'],
      'small+day':['gs','lgs','fpat','sp','rwy','ddays','s_hour','t_hour','day_del1h','day_miss','day_gs_med'],
      'small+season':['gs','lgs','fpat','sp','rwy','ddays','s_hour','t_hour','mcos','msin'],
      'small+day+season':['gs','lgs','fpat','sp','rwy','ddays','s_hour','t_hour','day_del1h','day_miss','day_gs_med','mcos','msin']}
normal=1150.
ps=np.zeros(len(y))
for m in range(1,13):
    te=mo==m; ps[te&(dd>=1)]=Lt['shift'][(~te)&(dd>=1)].mean()
def sse_m(p):
    e=(y-p)**2; return e.sum()/1e9, [round(e[mo==m].sum()/1e9,2) for m in (1,7)], [round(e[mo==m].sum()/1e9,1) for m in range(1,13)]
res={}
res['V7 rule']=np.where(gs>14000,gs,normal)
for name,feats in sets.items():
    pf=np.zeros(len(y))
    for m in range(1,13):
        te=mo==m
        c=lgb.LGBMClassifier(**pc); c.fit(Ft.loc[~te,feats],Lt.fill[~te]); pf[te]=c.predict_proba(Ft.loc[te,feats])[:,1]
    print(f"{name:18s} logloss {log_loss(Lt.fill,pf):.4f}")
    pf2=np.minimum(pf,1-ps)
    mix=pf2*gs+ps*(86400*dd+normal)+(1-pf2-ps)*normal
    res[f'mix[{name}]']=mix
    res[f'rule>14k else mix[{name}]']=np.where(gs>14000,gs,mix)
for k,v in res.items():
    s,jj,allm=sse_m(v); print(f"{k:40s} SSE {s:6.2f}  Jan,Jul {jj}  months {allm}")
# save best variant LOMO preds (rule>14k else mix[small+day+season]) using constant normal (will swap in model normal later)
feats=sets['small+day+season']; pf=np.zeros(len(y))
for m in range(1,13):
    te=mo==m
    c=lgb.LGBMClassifier(**pc); c.fit(Ft.loc[~te,feats],Lt.fill[~te]); pf[te]=c.predict_proba(Ft.loc[te,feats])[:,1]
pd.DataFrame({'MVT_ID':Lt.MVT_ID.values,'mo':mo,'y':y,'gs':gs,'ddays':dd,'pf':np.minimum(pf,1-ps),'ps':ps}).to_parquet('lirf_best_lomo.parquet')

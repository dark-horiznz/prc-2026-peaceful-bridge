exec(open('lirf.py').read().split("from sklearn.metrics")[0])
Lt=L[tr].copy(); Ft=F[tr]; y=Lt.y.values; gs=Lt.gs.values; dd=Ft.ddays.values
Lt['shift']=((Lt.fill==0)&(Lt.y>80000)).astype(int)
print("shift rows", Lt['shift'].sum(), "among ddays>=1:", Lt[dd>=1]['shift'].mean())
o=pd.read_parquet('lirf_oof.parquet'); pf=o.p_small.values
def sse(pred): return ((y-pred)**2).sum()/1e9
normal=1150.
res={}
res['V7 rule gs>14000']=np.where(gs>14000,gs,normal)
res['always gs']=gs
res['mix fill']=pf*gs+(1-pf)*normal
# LOMO shift rate among ddays>=1
ps=np.zeros(len(y))
for m in range(1,13):
    te=(Lt.mo==m).values
    r=Lt['shift'][(~te)&(dd>=1)].mean()
    ps[te&(dd>=1)]=r
# fill prob among non-shift: renormalise so pf+ps<=1
pf2=np.minimum(pf,1-ps)
res['mix fill+shift']=pf2*gs+ps*(86400*dd+normal)+(1-pf2-ps)*normal
# direct regression LOMO (V9-like) on LIRF missing only
pr=np.zeros(len(y))
feats=list(F.columns)
for m in range(1,13):
    te=(Lt.mo==m).values
    reg=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.03,num_leaves=7,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
    reg.fit(Ft.loc[~te,feats],y[~te]); pr[te]=reg.predict(Ft.loc[te,feats])
res['direct regression']=pr
res['0.5 mix+0.5 direct']=0.5*res['mix fill+shift']+0.5*pr
for k,v in res.items():
    per=[((y[Lt.mo.values==m]-v[Lt.mo.values==m])**2).sum()/1e9 for m in (1,4,7,10)]
    print(f"{k:28s} SSE {sse(v):7.2f}   Jan/Apr/Jul/Oct {np.round(per,2)}")

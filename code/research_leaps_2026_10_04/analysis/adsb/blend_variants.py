import pandas as pd, numpy as np
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import Ridge, HuberRegressor
pd.set_option('display.width',200)
A=pd.read_parquet("pilot_usable_rows_2025-01-15.parquet").assign(day='jan')
B=pd.read_parquet("pilot_usable_rows.parquet").assign(day='jul')   # written by the 2025-07-15 run
U=pd.concat([A,B],ignore_index=True)
U=U[U.pred.notna()&U.adsb_taxi_laststat.notna()].copy()
U['e_ls']=U.adsb_taxi_laststat-U.pred; U['e_mv']=U.adsb_taxi_move-U.pred
print("pooled usable rows",len(U), U.groupby('day').size().to_dict())
def cv(fn,groups=None,n=5,seed=0):
    oof=np.zeros(len(U)); kf=KFold(n,shuffle=True,random_state=seed)
    for tr,te in kf.split(U):
        oof[te]=fn(U.iloc[tr],U.iloc[te])
    return oof
def rm(p): return np.sqrt(((p-U.y.values)**2).mean())
base=rm(U.pred.values); print("pred alone RMSE",round(base,1))
res={}
# V0 naive ridge on pred + move
def v0(tr,te):
    m=Ridge(alpha=1.0).fit(tr[['pred','adsb_taxi_move']],tr.y); return m.predict(te[['pred','adsb_taxi_move']])
# V1 ridge using laststat
def v1(tr,te):
    m=Ridge(alpha=1.0).fit(tr[['pred','adsb_taxi_laststat']],tr.y); return m.predict(te[['pred','adsb_taxi_laststat']])
# V2 gated blend: use adsb only when |adsb-pred|<=gate; weight w fitted by least squares on gated rows
def mk_v2(gate):
    def f(tr,te):
        g=tr[tr.e_ls.abs()<=gate]; 
        # y-pred = w*(adsb-pred)
        w=np.sum((g.y-g.pred)*g.e_ls)/np.sum(g.e_ls**2)
        pr=te.pred.values.copy(); m=(te.e_ls.abs()<=gate).values
        pr[m]=te.pred.values[m]+w*te.e_ls.values[m]; return pr
    return f
# V3 huber on residual
def v3(tr,te):
    h=HuberRegressor(epsilon=1.35,alpha=0.0,fit_intercept=True).fit(tr[['e_ls']],tr.y-tr.pred); return te.pred.values+h.predict(te[['e_ls']])
for name,fn in [("V0 ridge pred+move (naive)",v0),("V1 ridge pred+laststat",v1),("V2 gate 300s",mk_v2(300)),("V2 gate 600s",mk_v2(600)),("V2 gate 1000s",mk_v2(1000)),("V3 Huber on residual",v3)]:
    o=np.mean([rm(cv(fn,seed=s)) for s in range(5)]) if False else None
    ro=[]; 
    for s in range(5):
        oo=cv(fn,seed=s); ro.append(((oo-U.y.values)**2).mean())
    mse=np.mean(ro); print(f"{name:30s} RMSE {np.sqrt(mse):6.1f}   MSE change vs pred: {100*(mse/np.mean((U.pred.values-U.y.values)**2)-1):+.1f}%")
# per-day report for V2 gate 600
for d,g in U.groupby('day'):
    oof=cv(mk_v2(600)); m=(U.day==d).values
    print(d,"n=",m.sum(),"pred RMSE",round(np.sqrt(((U.pred[m]-U.y[m])**2).mean()),1),"V2(600) RMSE",round(np.sqrt(((oof[m]-U.y.values[m])**2).mean()),1))
# share of usable rows where |adsb-pred| <= 600
print("share with |laststat-pred|<=600:",round((U.e_ls.abs()<=600).mean(),3))
# airport-level for V2
oof=cv(mk_v2(600)); U['oof']=oof
print(U.groupby(['day','apt']).apply(lambda g: pd.Series(dict(n=len(g),rmse_pred=np.sqrt(((g.pred-g.y)**2).mean()),rmse_blend=np.sqrt(((g.oof-g.y)**2).mean())))).round(1).to_string())

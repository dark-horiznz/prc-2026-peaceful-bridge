import pandas as pd, numpy as np, re, lightgbm as lgb, warnings
warnings.filterwarnings('ignore')
from load import load_all
from feats import TZ, build
pd.set_option('display.width',250)
df=load_all()
d=df[(df.PHASE=='DEP')].copy().reset_index(drop=True); d['apt']=d.ADEP.astype(str)
X=build()
assert (X.MVT_ID.values==d.MVT_ID.values).all()
d['gs']=(d.MVT_TIME_UTC-d.SCHED_TIME_UTC).dt.total_seconds(); d['miss']=d.AOBT_3_f.isna(); d['y']=d.TAXITIME_SEC
d['mo']=d.MVT_TIME_UTC.dt.month
k=(d.apt=='LIRF')&d.miss
L=d[k].copy(); XL=X[k.values].copy()
L['fill']=((L.y-L.gs).abs()<=10).astype(int)
fl=L.FLIGHT.astype(object).where(L.FLIGHT.notna(),'')
def rep(s):
    if not s: return 0
    m=re.match(r'^([A-Z]+)(\d.*)?$',s)
    if not m: return 3
    return 2 if len(m.group(1))>=4 else 1
F=pd.DataFrame(index=L.index)
F['gs']=L.gs; F['lgs']=np.log1p(L.gs.clip(0))
F['fpat']=fl.map(rep)
F['sp']=pd.to_numeric(L.STAND.astype(object).where(L.STAND.notna(),'0').str[0].str.replace(r'\D','0',regex=True),errors='coerce')
F['stand']=pd.to_numeric(L.STAND.astype(object).where(L.STAND.notna(),'0').str.extract(r'(\d+)',expand=False),errors='coerce')
F['rwy']=L.RUNWAY.astype(str).map({'25':0,'16R':1,'16L':2,'34L':3,'34R':4}).fillna(5)
Sl=L.SCHED_TIME_UTC.dt.tz_localize('UTC').dt.tz_convert('Europe/Rome'); Tl=L.MVT_TIME_UTC.dt.tz_localize('UTC').dt.tz_convert('Europe/Rome')
F['ddays']=(Tl.dt.normalize()-Sl.dt.normalize()).dt.days
F['s_hour']=Sl.dt.hour+Sl.dt.minute/60; F['t_hour']=Tl.dt.hour+Tl.dt.minute/60
F['dow']=Tl.dt.dayofweek
for c in ['dep_p60','arr_p60','tin_p60_mean','st_arr_gap1','st_arr_next','st_dep_prev_gap','st_arr_since_prevdep','st_arr_after_S','dep_since_sched','fn_num','cs_eq_flight','flight_id_missing']:
    F[c]=XL[c].values
F['mkt_na']=L.MARKET_SEGMENT_f.isna().astype(int)
tr=L.split=='train'
def cv_strat(F, L, feats, params, normal_pred):
    """LOMO: returns dict of predictions per strategy"""
    out={s:np.zeros(tr.sum()) for s in ['p']}
    Ft=F[tr]; Lt=L[tr]; idx=np.arange(tr.sum())
    p=np.zeros(len(Lt))
    for m in range(1,13):
        te=(Lt.mo==m).values
        if te.sum()==0: continue
        clf=lgb.LGBMClassifier(**params,verbose=-1)
        clf.fit(Ft.loc[~te,feats],Lt.fill[~te])
        p[te]=clf.predict_proba(Ft.loc[te,feats])[:,1]
    return p
from sklearn.metrics import roc_auc_score, log_loss
Lt=L[tr]; y=Lt.y.values; gs=Lt.gs.values
# 'normal' value: for non-fill rows, what's y? model as median of non-fill y by airport = ~1100 unless shifted
nf=Lt.fill==0
print("non-fill mean y", y[nf].mean(), "median", np.median(y[nf]), "share>80000", (y[nf]>80000).mean())
base_norm=1150.0
feats_small=['gs','lgs','fpat','sp','rwy','ddays','s_hour','t_hour']
feats_all=list(F.columns)
res={}
for name,feats,params in [('small',feats_small,dict(n_estimators=200,learning_rate=0.03,num_leaves=7,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.8)),
                          ('all',feats_all,dict(n_estimators=200,learning_rate=0.03,num_leaves=7,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.8)),
                          ('all_deeper',feats_all,dict(n_estimators=400,learning_rate=0.03,num_leaves=15,min_child_samples=20,subsample=0.8,subsample_freq=1,colsample_bytree=0.8))]:
    p=cv_strat(F,L,feats,params,None)
    print(name,"AUC",round(roc_auc_score(Lt.fill,p),4),"logloss",round(log_loss(Lt.fill,p),4), "base logloss", round(log_loss(Lt.fill,np.full(len(p),Lt.fill.mean())),4))
    res[name]=p
# strategies SSE on LIRF-missing train rows
def sse(pred): return ((y-pred)**2).sum()
normal=np.full(len(y),base_norm)
print("SSE (1e9) normal:", sse(normal)/1e9)
print("SSE V7 rule gs>14000:", sse(np.where(gs>14000,gs,normal))/1e9)
print("SSE always gs:", sse(gs)/1e9)
# oracle group rate by gs bins (LOMO not needed approx)
for name,p in res.items():
    print(f"SSE mixture[{name}]:", sse(p*gs+(1-p)*normal)/1e9)
# per-bin prior
def lomo_rate(bins):
    p=np.zeros(len(y))
    b=pd.cut(gs,bins,labels=False)
    for m in range(1,13):
        te=(Lt.mo==m).values
        rates=pd.Series(Lt.fill.values[~te]).groupby(b[~te]).mean()
        p[te]=pd.Series(b[te]).map(rates).fillna(Lt.fill.mean()).values
    return p
pb=lomo_rate([-1e9,3600,7200,14000,1e9])
print("SSE mixture[gs-bin rate]:", sse(pb*gs+(1-pb)*normal)/1e9)
print("oracle (perfect fill knowledge):", sse(np.where(Lt.fill==1,gs,normal))/1e9)
pd.DataFrame({'MVT_ID':Lt.MVT_ID.values,'y':y,'gs':gs,'fill':Lt.fill.values,'mo':Lt.mo.values,**{f'p_{k}':v for k,v in res.items()},'p_bin':pb}).to_parquet('lirf_oof.parquet')

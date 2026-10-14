import pandas as pd, numpy as np, time, lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
t0=time.time()
F=pd.read_parquet("<scratch>")
F=F[F.apt=='LIRF'].copy()
A=pd.read_parquet("<scratch>")
A['apt']=np.where(A.PHASE=='DEP',A.ADEP.astype(str),A.ADES.astype(str))
A=A[A.apt=='LIRF'].copy()
for c in ['STAND','FLIGHT','AIRCRAFT_OPERATOR_f']: A[c]=A[c].astype(str)
dep=A[A.PHASE=='DEP'][['MVT_ID','MVT_TIME_UTC','SCHED_TIME_UTC','STAND','AIRCRAFT_OPERATOR_f','FLIGHT','split']].copy()
arr=A[(A.PHASE=='ARR')&A.BLOCK_TIME_UTC.notna()].copy()
arr['arr_echo']=((arr.BLOCK_TIME_UTC-arr.SCHED_TIME_UTC).dt.total_seconds().abs()<=6).astype(float)
arr['arr_bms']=(arr.BLOCK_TIME_UTC-arr.SCHED_TIME_UTC).dt.total_seconds()
arr['arr_tin']=arr.TAXITIME_SEC
a=arr[['BLOCK_TIME_UTC','STAND','AIRCRAFT_OPERATOR_f','arr_echo','arr_bms','arr_tin']].rename(columns={'BLOCK_TIME_UTC':'t','AIRCRAFT_OPERATOR_f':'op_a'}).sort_values('t')
d=dep.assign(t=dep.MVT_TIME_UTC).sort_values('t')
# prev arrival same stand
m=pd.merge_asof(d,a.rename(columns={'arr_echo':'pa_echo','arr_bms':'pa_bms','arr_tin':'pa_tin','t':'pa_t'}).assign(t=a.t.values),on='t',by='STAND',direction='backward',tolerance=pd.Timedelta(hours=8))
m['pa_gap']=(m.t-m.pa_t).dt.total_seconds()
# prev arrival same stand+op
m2=pd.merge_asof(d,a.rename(columns={'arr_echo':'pao_echo','arr_bms':'pao_bms','t':'pao_t'}).assign(t=a.t.values),left_on='t',right_on='t',left_by=['STAND','AIRCRAFT_OPERATOR_f'],right_by=['STAND','op_a'],direction='backward',tolerance=pd.Timedelta(hours=8))
m['pao_echo']=m2.pao_echo.values if len(m2)==len(m) else np.nan
# NOTE merge_asof sorted by t both; keep order consistent
m['pao_echo']=m2['pao_echo'].values
# next arrival same stand after takeoff (forward)
m3=pd.merge_asof(d,a.rename(columns={'arr_echo':'na_echo','arr_bms':'na_bms','t':'na_t'}).assign(t=a.t.values),on='t',by='STAND',direction='forward',tolerance=pd.Timedelta(hours=8))
m['na_echo']=m3.na_echo.values; m['na_gap']=(m3.na_t-m3.t).dt.total_seconds().values
# count of echo arrivals at same stand in previous 24h and rate
a2=a.sort_values(['STAND','t']).reset_index(drop=True)
a2['t_ns']=a2.t.astype('int64')
res_cnt=np.full(len(m),np.nan); res_rate=np.full(len(m),np.nan)
mm=m.reset_index(drop=True); mm['t_ns']=mm.t.astype('int64')
grp=dict(tuple(a2.groupby('STAND')))
unit=1e3  # datetime64[us] -> int64 us ; 24h in us = 86400e6
H24=86400*10**6
for st,idx in mm.groupby('STAND').groups.items():
    g=grp.get(st)
    if g is None: continue
    ts=g.t_ns.values; ec=g.arr_echo.values; cs=np.r_[0,np.cumsum(ec)]
    q=mm.loc[idx,'t_ns'].values
    lo=np.searchsorted(ts,q-H24,'left'); hi=np.searchsorted(ts,q,'left')
    c=hi-lo
    res_cnt[idx]=np.where(c>0,cs[hi]-cs[lo],np.nan)
    res_rate[idx]=np.where(c>0,(cs[hi]-cs[lo])/np.maximum(c,1),np.nan)
mm['st24_echo_n']=res_cnt; mm['st24_echo_rate']=res_rate
# operator-level arrival echo rate previous 24h (operator at airport)
a3=a.sort_values(['op_a','t']).reset_index(drop=True); a3['t_ns']=a3.t.astype('int64')
grp3=dict(tuple(a3.groupby('op_a')))
r2=np.full(len(mm),np.nan)
for op,idx in mm.groupby('AIRCRAFT_OPERATOR_f').groups.items():
    g=grp3.get(op)
    if g is None: continue
    ts=g.t_ns.values; ec=g.arr_echo.values; cs=np.r_[0,np.cumsum(ec)]
    q=mm.loc[idx,'t_ns'].values
    lo=np.searchsorted(ts,q-H24,'left'); hi=np.searchsorted(ts,q,'left'); c=hi-lo
    r2[idx]=np.where(c>0,(cs[hi]-cs[lo])/np.maximum(c,1),np.nan)
mm['op24_echo_rate']=r2
newcols=['pa_echo','pa_bms','pa_tin','pa_gap','pao_echo','na_echo','na_gap','st24_echo_n','st24_echo_rate','op24_echo_rate']
mm=mm[['MVT_ID']+newcols]
X=F.merge(mm,on='MVT_ID',how='left')
print("merged",X.shape,"elapsed",round(time.time()-t0,1))
X['is_copy']=((X.y-X.g_SCHED).abs()<=10).astype(int)
catcols=[c for c in X.columns if c.startswith('c_')]
for c in catcols: X[c]=X[c].astype('category')
base=[c for c in F.columns if c not in ['MVT_ID','split','period','y','apt']]
def run(feats,tag):
    tr=X[(X.split=='train')&(~X.period.isin([202501,202507]))&X.y.notna()]
    va=X[(X.split=='train')&(X.period.isin([202501,202507]))&X.y.notna()]
    p=dict(objective='binary',learning_rate=0.05,num_leaves=63,min_data_in_leaf=50,feature_fraction=0.7,bagging_fraction=0.8,bagging_freq=1,lambda_l2=5,verbose=-1,num_threads=8,seed=1)
    dtr=lgb.Dataset(tr[feats],tr.is_copy); dva=lgb.Dataset(va[feats],va.is_copy)
    mdl=lgb.train(p,dtr,2000,valid_sets=[dva],callbacks=[lgb.early_stopping(100,verbose=False)])
    pv=mdl.predict(va[feats],num_iteration=mdl.best_iteration)
    print(f"{tag}: iters={mdl.best_iteration} AUC={roc_auc_score(va.is_copy,pv):.4f} logloss={log_loss(va.is_copy,pv):.4f}")
    return va[['MVT_ID','y','g_SCHED','is_copy']].assign(p=pv), mdl
vb,mb=run(base,"baseline feats")
vn,mn=run(base+newcols,"baseline + same-stand arrival echo feats")
# SSE effect using production normal branch n for LIRF rows
V=pd.read_parquet("<project_root>/prc_taxi_v10_research/outputs/kaggle_v11/validation_oof.parquet")
V=V[V.apt=='LIRF'][['MVT_ID','n','p','pred','y']].rename(columns={'p':'p_prod','y':'y_v','pred':'pred_prod'})
def sse(v,pcol):
    j=v.merge(V,on='MVT_ID')
    pr=j[pcol]*j.g_SCHED+(1-j[pcol])*j.n
    return ((j.y-pr)**2).sum(), len(j)
for tag,v in [("prod p",vb.merge(V[['MVT_ID','p_prod']],on='MVT_ID').assign(p=lambda d:d.p_prod)),("my baseline",vb),("my +new",vn)]:
    s,n=sse(v,'p'); print(f"LIRF SSE {tag:12s} = {s:.4e}  (overall-MSE units {s/344419:,.0f}) n={n}")
imp=pd.Series(mn.feature_importance('gain'),index=base+newcols).sort_values(ascending=False)
print("\ntop features by gain:\n",imp.head(15).round(0).to_string())
print("new feature gains:",imp[newcols].round(0).to_dict())

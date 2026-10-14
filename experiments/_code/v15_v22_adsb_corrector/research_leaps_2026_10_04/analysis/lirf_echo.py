import pandas as pd, numpy as np, time
t0=time.time()
df=pd.read_parquet("<scratch>")
print(df.shape, df.columns.tolist()); print(df.split.value_counts().to_dict())
df['apt']=np.where(df.PHASE=='DEP',df.ADEP.astype(str),df.ADES.astype(str))
for c in ['STAND','FLIGHT','RUNWAY','AIRCRAFT_TYPE','AIRCRAFT_OPERATOR_f']:
    df[c]=df[c].astype(str)
L=df[df.apt=='LIRF'].copy()
dep=L[L.PHASE=='DEP'].copy(); arr=L[(L.PHASE=='ARR')&L.BLOCK_TIME_UTC.notna()].copy()
dep['D']=(dep.MVT_TIME_UTC-dep.SCHED_TIME_UTC).dt.total_seconds()
dep['y']=dep.TAXITIME_SEC
dep['is_copy']=((dep.y-dep.D).abs()<=10)
arr['arr_echo']=((arr.BLOCK_TIME_UTC-arr.SCHED_TIME_UTC).dt.total_seconds().abs()<=6)
print("LIRF dep rows",len(dep)," train rows w/ label:",dep.y.notna().sum()," copy rate (train):",round(dep[dep.split=='train'].is_copy.mean(),4))
print("LIRF arr rows",len(arr)," arr echo rate (train):",round(arr[arr.split=='train'].arr_echo.mean(),4)," (rank):",round(arr[arr.split=='rank'].arr_echo.mean(),4))
# 1) link each departure to most recent arrival at same stand within 8h (any operator) and same op
dep=dep.sort_values('MVT_TIME_UTC'); arr=arr.sort_values('BLOCK_TIME_UTC')
d=dep[['MVT_ID','MVT_TIME_UTC','SCHED_TIME_UTC','STAND','AIRCRAFT_OPERATOR_f','FLIGHT','split','y','D','is_copy','AIRCRAFT_TYPE']].copy()
a=arr[['BLOCK_TIME_UTC','MVT_TIME_UTC','SCHED_TIME_UTC','STAND','AIRCRAFT_OPERATOR_f','arr_echo','FLIGHT','AIRCRAFT_TYPE']].rename(columns={'BLOCK_TIME_UTC':'inb','MVT_TIME_UTC':'land','SCHED_TIME_UTC':'sched_a','AIRCRAFT_OPERATOR_f':'op_a','FLIGHT':'fl_a','AIRCRAFT_TYPE':'type_a'}).copy()
a['t']=a.inb
d['t']=d.MVT_TIME_UTC
m1=pd.merge_asof(d.sort_values('t'),a.sort_values('t'),on='t',by='STAND',direction='backward',tolerance=pd.Timedelta(hours=8))
m1['has']=m1.inb.notna()
tr=m1[(m1.split=='train')&m1.has]
print("\n[A] prev arrival at same STAND (<=8h), any operator: coverage",round(m1[m1.split=='train'].has.mean(),3))
print(tr.groupby('arr_echo').is_copy.agg(['mean','size']).rename(columns={'mean':'P(dep copy)'}))
# same op
m2=pd.merge_asof(d.sort_values('t'),a.sort_values('t'),left_on='t',right_on='t',left_by=['STAND','AIRCRAFT_OPERATOR_f'],right_by=['STAND','op_a'],direction='backward',tolerance=pd.Timedelta(hours=8))
m2['has']=m2.inb.notna(); tr2=m2[(m2.split=='train')&m2.has]
print("\n[B] prev arrival same STAND & OPERATOR: coverage",round(m2[m2.split=='train'].has.mean(),3))
print(tr2.groupby('arr_echo').is_copy.agg(['mean','size']).rename(columns={'mean':'P(dep copy)'}))
# base rate by whether the dep has big D
for name,mm in [('A',tr),('B',tr2)]:
    big=mm[mm.D>1800]
    print(f"\n[{name}] restricted to departures with D>1800s (delayed): n={len(big)}")
    print(big.groupby('arr_echo').is_copy.agg(['mean','size']).rename(columns={'mean':'P(dep copy)'}))
# 2) windowed arrival-echo rates around departure's scheduled time
arr2=arr[['SCHED_TIME_UTC','arr_echo','split']].copy()
aT=arr.MVT_TIME_UTC.values.astype('int64'); ae=arr.arr_echo.values.astype(int)
order=np.argsort(aT); aT=aT[order]; ae=ae[order]; cs=np.r_[0,np.cumsum(ae)]
q=dep.MVT_TIME_UTC.values.astype('int64')
NS=10**9*1  # datetime64[ns]? check unit
print("dtype",dep.MVT_TIME_UTC.dtype)
unit = 1e9 if str(dep.MVT_TIME_UTC.dtype).endswith('[ns]') else (1e6 if str(dep.MVT_TIME_UTC.dtype).endswith('[us]') else 1e9)
for w in [1800,3600,3*3600,6*3600,12*3600]:
    lo=np.searchsorted(aT,q-w*unit); hi=np.searchsorted(aT,q+w*unit)
    c=hi-lo; rate=np.where(c>0,(cs[hi]-cs[lo])/np.maximum(c,1),np.nan)
    dep[f'ae_w{w}']=rate
trd=dep[dep.split=='train'].copy()
from sklearn.metrics import roc_auc_score
print("\n[C] AUC of windowed arrival-echo rate for departure copy (LIRF train):")
for w in [1800,3600,3*3600,6*3600,12*3600]:
    g=trd[trd[f'ae_w{w}'].notna()]
    print(f"  +-{w/3600:.1f}h window: AUC={roc_auc_score(g.is_copy,g[f'ae_w{w}']):.3f}  (n={len(g)})")
g=trd[(trd.D>1800)&trd['ae_w3600'].notna()]
print("  restricted D>1800: AUC +-1h:",round(roc_auc_score(g.is_copy,g['ae_w3600']),3)," +-6h:",round(roc_auc_score(g.is_copy,g['ae_w21600']),3))
print("elapsed",round(time.time()-t0,1))
dep.to_parquet("lirf_dep_echo.parquet")

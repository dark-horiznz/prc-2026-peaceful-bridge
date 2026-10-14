import pandas as pd, numpy as np
pd.set_option('display.width',220)
O="<project_root>/prc_taxi_v10_research/outputs/"
v=pd.read_parquet(O+"kaggle_v11/validation_oof.parquet")
F=pd.read_parquet("<scratch>",columns=['MVT_ID','g_AOBT','g_SCHED','c_fpref','c_stand_pref','c_rwy','hour_utc','aobt_missing','a_minus_s','a_minus_e'])
v=v.merge(F[['MVT_ID','g_SCHED','c_fpref','c_stand_pref','c_rwy','hour_utc','a_minus_s','a_minus_e']].rename(columns={'g_SCHED':'D'}),on='MVT_ID',how='left',suffixes=('','_f'))
v['is_copy']=(v.y-v.D).abs()<=10
L=v[(v.apt=='LIRF')&(~v.is_copy)&(v.y<=7200)&(v.aobt_missing==0)].copy()
L['r']=L.y-L.n
print("LIRF ordinary NM-present non-copy rows:",len(L)," RMSE(n)=",round(np.sqrt((L.r**2).mean()),1))
print("residual quantiles:",L.r.quantile([.01,.05,.25,.5,.75,.95,.99]).round(0).to_dict())
for thr in [500,1000,1800,3000]:
    m=L.r>thr; print(f" r>{thr}: rows {m.mean():.3%}  share of SSE {((L.r[m])**2).sum()/((L.r)**2).sum():.1%}")
big=L[L.r>1800]
print("\nrows with residual>1800:",len(big))
print("g_AOBT (proxy) quantiles in these:",big.g_AOBT.quantile([.1,.5,.9]).round(0).to_dict()," vs all LIRF:",L.g_AOBT.quantile([.1,.5,.9]).round(0).to_dict())
print("y quantiles in big:",big.y.quantile([.1,.5,.9]).round(0).to_dict()," D quantiles:",big.D.quantile([.1,.5,.9]).round(0).to_dict())
print("share by flight prefix (top):"); print((big.c_fpref.value_counts(normalize=True).head(8)).round(3).to_dict(), " vs base", L.c_fpref.value_counts(normalize=True).head(8).round(3).to_dict())
print("hour_utc dist big:",big.hour_utc.value_counts(normalize=True).sort_index().round(3).to_dict())
# y vs D relation in the big group
print("\nin big group: corr(y,D)=",round(np.corrcoef(big.y,big.D)[0,1],3)," median(y-D)=",round((big.y-big.D).median(),0))
print("fraction of big with |y - (D - k)| small? y/D quantiles:",(big.y/big.D.clip(1)).quantile([.1,.5,.9]).round(2).to_dict())
# is the big group 'BLOCK earlier than NM AOBT': y - g_AOBT
print("y-g_AOBT quantiles in big:",(big.y-big.g_AOBT).quantile([.1,.5,.9]).round(0).to_dict())

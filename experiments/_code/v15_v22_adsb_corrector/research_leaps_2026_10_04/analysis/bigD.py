import pandas as pd, numpy as np
pd.set_option('display.width',250)
F=pd.read_parquet("<scratch>",columns=['MVT_ID','split','period','apt','y','g_SCHED','aobt_missing','g_AOBT','c_fpref','c_flight','hour_utc'])
R=pd.read_parquet("<project_root>/prc_taxi_v10_research/outputs/blend_v13/rank_components_v13.parquet")[['MVT_ID','pred','p','n','rule']]
tr=F[F.split=='train'].copy(); rk=F[F.split=='rank'].merge(R,on='MVT_ID',how='left')
tr['cls']=np.select([ (tr.y-tr.g_SCHED).abs()<=10, tr.y>80000, tr.y<=7200],['echo(y=D)','y>80000(+24h)','normal<=7200'],'other')
bins=[14400,20000,30000,45000,70000,200000]
tr['Dbin']=pd.cut(tr.g_SCHED,bins); rk['Dbin']=pd.cut(rk.g_SCHED,bins)
print("TRAIN: rows with D>14400 by D-bin x label class")
print(pd.crosstab(tr.Dbin,tr.cls,margins=True).to_string())
print("\nTRAIN D>14400 by airport x class")
t2=tr[tr.g_SCHED>14400]
print(pd.crosstab(t2.apt,t2.cls,margins=True).to_string())
print("\nTRAIN D>40000 by airport x class and NM-missing")
t3=tr[tr.g_SCHED>40000]
print(pd.crosstab([t3.apt,t3.aobt_missing],t3.cls).to_string())
print("\nRANK: rows with D>14400 by D-bin x airport x aobt_missing")
r2=rk[rk.g_SCHED>14400]
print(pd.crosstab([r2.Dbin],[r2.apt]).to_string())
print("\nRANK D>14400: aobt_missing counts by airport:", r2.groupby('apt').aobt_missing.agg(['sum','size']).T.to_string())
print("\nRANK D>40000 rows (all) with our v13 pred:")
print(rk[rk.g_SCHED>40000][['MVT_ID','apt','g_SCHED','aobt_missing','g_AOBT','c_flight','pred','p','n','rule']].sort_values('g_SCHED',ascending=False).to_string(index=False))

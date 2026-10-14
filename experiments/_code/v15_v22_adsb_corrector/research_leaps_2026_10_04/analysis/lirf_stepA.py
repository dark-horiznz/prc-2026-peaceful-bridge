import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
A=pd.read_parquet("<scratch>")
A['apt']=np.where(A.PHASE=='DEP',A.ADEP.astype(str),A.ADES.astype(str))
d=A[(A.PHASE=='DEP')&(A.apt=='LIRF')].copy()
d['D']=(d.MVT_TIME_UTC-d.SCHED_TIME_UTC).dt.total_seconds()
d['y']=d.TAXITIME_SEC
d['nm_missing']=d.AOBT_3_f.isna()
loc=lambda s: s.dt.tz_localize('UTC').dt.tz_convert('Europe/Rome')
d['mvt_loc']=loc(d.MVT_TIME_UTC); d['sch_loc']=loc(d.SCHED_TIME_UTC)
d['cross_days']=(d.mvt_loc.dt.normalize().dt.tz_localize(None)-d.sch_loc.dt.normalize().dt.tz_localize(None)).dt.days
# date of (MVT - 20min) vs sched
est=(d.MVT_TIME_UTC-pd.Timedelta(minutes=17)); d['cross_est']=(loc(est).dt.normalize().dt.tz_localize(None)-d.sch_loc.dt.normalize().dt.tz_localize(None)).dt.days
d['cross_utc']=(d.MVT_TIME_UTC.dt.normalize()-d.SCHED_TIME_UTC.dt.normalize()).dt.days
d['cls']=np.select([(d.y-d.D).abs()<=10,(d.y>80000)&(d.y<92000),d.y<=7200],['echo','plus24h','normal'],'other')
tr=d[(d.split=='train')&d.nm_missing&(d.D>14400)].copy()
print("LIRF train NM-missing & D>14400: n=",len(tr))
print(pd.crosstab(pd.cut(tr.D,[14400,20000,30000,40000,60000,80000,200000]),tr.cls,margins=True))
print("\nby cross_est (local date diff of est actual pushback vs sched date):")
print(pd.crosstab(tr.cross_est,tr.cls,margins=True))
print("\nby cross_utc:")
print(pd.crosstab(tr.cross_utc,tr.cls,margins=True))
print("\nall NM-missing D>14400 rows with class != normal:")
x=tr[tr.cls!='normal'].sort_values('D')
print(x[['FLIGHT','SCHED_TIME_UTC','MVT_TIME_UTC','D','y','cls','cross_est','cross_utc','STAND','AIRCRAFT_TYPE']].to_string(index=False))
print("\nNORMAL-class rows (NM-missing, D>14400) sample:")
print(tr[tr.cls=='normal'].sort_values('D',ascending=False)[['FLIGHT','SCHED_TIME_UTC','MVT_TIME_UTC','D','y','cross_est','cross_utc']].head(15).to_string(index=False))
# ranking set: step-A cell
rk=d[(d.split=='rank')&d.nm_missing&(d.D>14400)].copy()
print("\nRANK LIRF NM-missing D>14400: n=",len(rk))
print(rk.sort_values('D')[['MVT_ID','FLIGHT','SCHED_TIME_UTC','MVT_TIME_UTC','D','cross_est','cross_utc','STAND']].to_string(index=False))

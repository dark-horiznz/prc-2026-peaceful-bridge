#!/usr/bin/env python3
"""Local-only Rome research; departure BLOCK/TAXITIME never used as features.
Arrival block times are allowed; target encodings are built within outer folds.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import os
ALL=os.environ['PRC_MOVEMENTS']
ADSB=os.environ['PRC_ADSB_RAW']
def seconds(s):
    a=s.to_numpy(dtype='datetime64[ns]').astype('int64')/1e9
    a[s.isna().to_numpy()]=np.nan
    return a
def local(s):
    return s.dt.tz_localize('UTC').dt.tz_convert('Europe/Rome').dt.tz_localize(None)
def rolling_stats(queries,events,qkey,ekey,window,prefix,exclude_airline=False):
    """Arrival events strictly before takeoff; rates smooth with 3 observations."""
    def calc(q,e,qk,ek):
        result=np.zeros((len(q),4));groups=e.groupby(ek,observed=True).indices
        for key,ids in q.groupby(qk,observed=True).indices.items():
            ei=groups.get(key)
            if ei is None: continue
            ev=e.iloc[ei].sort_values('event_sec');t=ev.event_sec.to_numpy()
            vals=np.column_stack([np.ones(len(ev)),ev.arr_copy,ev.arr_invalid,ev.arr_nm_missing])
            cum=np.vstack([np.zeros((1,4)),np.cumsum(vals,axis=0)])
            qt=q.iloc[ids].take_sec.to_numpy();hi=np.searchsorted(t,qt,side='left');lo=np.searchsorted(t,qt-window,side='left')
            result[ids]=cum[hi]-cum[lo]
        return result
    sums=calc(queries,events,qkey,ekey)
    if exclude_airline:
        q=queries.copy();e=events.copy();q['_x']=q[qkey].astype(str)+'|'+q.airline;e['_x']=e[ekey].astype(str)+'|'+e.airline
        sums-=calc(q,e,'_x','_x')
    n=np.maximum(sums[:,0],0);out=pd.DataFrame(index=queries.index);out[prefix+'_count']=n.astype('float32')
    for j,name,prior in [(1,'copy',.18),(2,'invalid',.03),(3,'nm_missing',.04)]:
        out[prefix+'_'+name]=((sums[:,j]+prior*3)/(n+3)).astype('float32')
    return out

def arrival_link(dep,arr,query_time,by,prefix,tolerance,prior_only=False):
    l=dep[['MVT_ID','STAND','AIRCRAFT_TYPE','airline','take_sec','sched_sec']].copy();l['_query']=query_time;r=arr.copy()
    for c in by:l[c]=l[c].astype(str);r[c]=r[c].astype(str)
    l=l[l._query.notna()].sort_values('_query')
    r['_time']=r.MVT_TIME_UTC if prefix=='tail_arr' else pd.to_datetime(r.event_sec,unit='s')
    r['_time']=r._time.astype('datetime64[ns]');l['_query']=l._query.astype('datetime64[ns]');r=r.sort_values('_time')
    z=pd.merge_asof(l,r,left_on='_query',right_on='_time',by=by,direction='backward' if prior_only else 'nearest',tolerance=pd.Timedelta(seconds=tolerance),suffixes=('_dep','_arr'))
    z=z.set_index('MVT_ID_dep').reindex(dep.MVT_ID);z.index=dep.index
    valid=z.MVT_ID_arr.notna()&(z.event_sec<dep.take_sec);o=pd.DataFrame(index=dep.index);o[prefix+'_found']=valid.astype('int8')
    for c in ['arr_copy','arr_block_sched','arr_taxi','arr_delay','arr_invalid','arr_nm_missing','arr_arvt_block','arr_block_second']:
        o[prefix+'_'+c]=z[c].where(valid).astype('float32')
    o[prefix+'_match_abs_sec']=(z._query-z._time).dt.total_seconds().abs().where(valid).astype('float32')
    o[prefix+'_block_to_sched']=(dep.sched_sec-z.block_sec).where(valid).astype('float32')
    o[prefix+'_block_to_take']=(dep.take_sec-z.block_sec).where(valid).astype('float32')
    for c in ['STAND','AIRCRAFT_TYPE','airline']:
        o[prefix+'_same_'+c.lower()]=valid.astype('int8') if c in by else (z[c+'_dep'].astype(str).eq(z[c+'_arr'].astype(str))&valid).astype('int8')
    o[prefix+'_sched_before_inblock']=(o[prefix+'_block_to_sched']<0).where(valid).astype('float32')
    return o

def main():
    cols=['MVT_ID','split','PHASE','ADEP','ADES','FLIGHT','STAND','AIRCRAFT_TYPE','AIRCRAFT_OPERATOR_f','MVT_TIME_UTC','BLOCK_TIME_UTC','SCHED_TIME_UTC','ARVT_3_f','AOBT_3_f','LOBT_f']
    a=pd.read_parquet(ALL,columns=cols);d=a[(a.PHASE=='DEP')&(a.ADEP=='LIRF')].copy().sort_values('MVT_ID').reset_index(drop=True)
    r=a[(a.PHASE=='ARR')&(a.ADES=='LIRF')&a.BLOCK_TIME_UTC.notna()].copy().reset_index(drop=True)
    for f in [d,r]:
        for c in ['MVT_TIME_UTC','BLOCK_TIME_UTC','SCHED_TIME_UTC']:f[c]=f[c].astype('datetime64[ns]')
        f['airline']=f.FLIGHT.astype(str).str[:3];f['stand_num']=pd.to_numeric(f.STAND.astype(str).str.extract(r'(\d+)',expand=False),errors='coerce')
        f['stand_hundred']=(f.stand_num//100).fillna(-1).astype(int).astype(str);f['stand_ten']=(f.stand_num//10).fillna(-1).astype(int).astype(str)
        f['take_sec']=seconds(f.MVT_TIME_UTC);f['sched_sec']=seconds(f.SCHED_TIME_UTC)
    r['block_sec']=seconds(r.BLOCK_TIME_UTC);r['event_sec']=np.maximum(r.take_sec,r.block_sec)
    r['arr_block_sched']=r.block_sec-r.sched_sec;r['arr_copy']=(r.arr_block_sched.abs()<=6).astype('int8')
    r['arr_taxi']=r.block_sec-r.take_sec;r['arr_invalid']=((r.arr_taxi<0)|(r.arr_taxi>7200)).astype('int8');r['arr_delay']=r.take_sec-r.sched_sec
    r['arr_nm_missing']=r.AOBT_3_f.isna().astype('int8');r['arr_arvt_block']=seconds(r.ARVT_3_f)-r.block_sec;r['arr_block_second']=r.BLOCK_TIME_UTC.dt.second;r['month']=r.SCHED_TIME_UTC.dt.month
    r.to_parquet('rome_arrival_context.parquet',index=False)
    acols=['MVT_ID','hex','reg','actype','prev_landing','prev_inblock','turn_min','partial','st_known','unc_st','taxi_left_st','taxi_at_st','taxi_first','n_pts','max_gap','stand_lat','stand_lon','first_lat','first_lon','dt_takeoff','match_cs','rest_dur','st_dist_min','d_first_st']
    ads=pd.read_parquet(ADSB,columns=acols);assert not ads.MVT_ID.duplicated().any();d=d.merge(ads,on='MVT_ID',how='left',validate='one_to_one')
    o=d[['MVT_ID','split','SCHED_TIME_UTC','MVT_TIME_UTC','FLIGHT','airline','stand_hundred','stand_ten']].copy();o['month']=d.SCHED_TIME_UTC.dt.month.astype('int8');o['take_sec']=d.take_sec;o['sched_sec']=d.sched_sec
    for c in ['reg','hex']:o[c]=d[c].replace({'':None,'nan':None})
    o['tail']=o.reg.fillna(o.hex);o['reg_country']=o.reg.str.extract(r'^([A-Z0-9]+)-',expand=False);o['hex_country']=o.hex.str[:3]
    sl,tl=local(d.SCHED_TIME_UTC),local(d.MVT_TIME_UTC)
    for name,s in [('sched',sl),('take',tl)]:
        for part in ['hour','minute','dayofweek','second']:o['clock_'+name+'_'+part]=getattr(s.dt,part).astype('int16')
        o['clock_'+name+'_mod']=s.dt.hour*60+s.dt.minute
    o['clock_day_diff']=(tl.dt.normalize()-sl.dt.normalize()).dt.days.astype('int16');o['clock_sched_5min']=(sl.dt.minute%5==0).astype('int8');o['clock_sched_15min']=(sl.dt.minute%15==0).astype('int8')
    o['clock_midnight_rollover']=((o.clock_day_diff>0)&(sl.dt.hour>=18)).astype('int8');o['clock_sched_previous_day']=(o.clock_day_diff>0).astype('int8');o['clock_before_schedule']=(d.take_sec<d.sched_sec).astype('int8')
    for c in acols[6:]:o['ads_'+c]=d[c].astype(float).astype('float32')
    o['ads_has_tail']=o['tail'].notna().astype('int8')
    for c in ['prev_landing','prev_inblock']:
        o['ads_'+c+'_to_take']=(d.take_sec-d[c]).astype('float32');o['ads_'+c+'_to_sched']=(d.sched_sec-d[c]).astype('float32')
    seq=o[o['tail'].notna()].sort_values(['tail','take_sec']).copy();seq['local_day']=local(seq.MVT_TIME_UTC).dt.normalize();g=seq.groupby('tail',observed=True)
    for v in ['take_sec','sched_sec']:seq['tail_prev_'+v+'_gap']=seq[v]-g[v].shift()
    seq['tail_prev_same_day']=seq.local_day.eq(g.local_day.shift()).astype('int8');seq['tail_day_sequence']=seq.groupby(['tail','local_day']).cumcount();seq['tail_prev_delay']=g.take_sec.shift()-g.sched_sec.shift()
    for c in seq.columns:
        if c.startswith('tail_'):o[c]=seq[c].reindex(o.index).astype('float32')
    o=pd.concat([o,arrival_link(d,r,pd.to_datetime(d.prev_landing,unit='s'),['airline','AIRCRAFT_TYPE'],'tail_arr',900)],axis=1)
    o=pd.concat([o,arrival_link(d,r,d.MVT_TIME_UTC,['STAND','AIRCRAFT_TYPE'],'stand_arr',43200,True)],axis=1)
    for key in ['stand_hundred','stand_ten']:
        for w in [3600,21600,86400]:o=pd.concat([o,rolling_stats(d,r,key,key,w,f'ops_{key}_{w}',True)],axis=1)
    for p in ['tail_arr','stand_arr']:
        o[p+'_copy_x_negative_turn']=o[p+'_arr_copy']*o[p+'_sched_before_inblock'];o[p+'_copy_x_arr_delay']=o[p+'_arr_copy']*o[p+'_arr_delay'];o[p+'_copy_x_turn']=o[p+'_arr_copy']*o[p+'_block_to_sched'].clip(-7200,43200)
    assert len(o)==len(d) and not o.MVT_ID.duplicated().any();assert not any(c in o for c in ['BLOCK_TIME_UTC','TAXITIME_SEC','cp','y'])
    o.to_parquet('rome_candidate_raw_features.parquet',index=False)
    coverage=o.groupby([o.split,o.MVT_TIME_UTC.dt.to_period('M').astype(str)]).agg(rows=('MVT_ID','size'),tails=('ads_has_tail','sum'),tail_arrivals=('tail_arr_found','sum'));coverage.to_csv('feature_coverage.csv')
    Path('feature_build_audit.json').write_text(json.dumps({'rows':len(o),'columns':len(o.columns),'departure_label_columns_used':False,'arrival_rows':len(r),'tail_match_n':int(o.tail_arr_found.sum()),'tail_match_same_stand':float(o.loc[o.tail_arr_found.eq(1),'tail_arr_same_stand'].mean())},indent=2))
    print(coverage.to_string(),flush=True);print('wrote',o.shape,flush=True)
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Two additional label-free hypotheses: NM creation order and outbound ARR source.
Source ARR may be after departure: usable for retrospective Jan/Jul inference,
not a real-time pre-departure deployment. No departure BLOCK used.
"""
import numpy as np,pandas as pd
from build_rome_features import ALL,ADSB,seconds,arrival_link
from pathlib import Path
import json

def main():
    cols=['MVT_ID','FLIGHT_ID','split','PHASE','ADEP','ADES','FLIGHT','MVT_TIME_UTC','SCHED_TIME_UTC','BLOCK_TIME_UTC','LOBT_f','AOBT_3_f','ARVT_3_f','AIRCRAFT_TYPE','STAND']
    a=pd.read_parquet(ALL,columns=cols)
    d=a[(a.PHASE=='DEP')&(a.ADEP=='LIRF')].copy().sort_values('MVT_ID').reset_index(drop=True)
    dep=a[a.PHASE=='DEP'].copy();dep['day']=dep.SCHED_TIME_UTC.dt.normalize()
    # Flight identifiers are NM plan IDs, shared by origin and destination rows.
    # Day centering removes the absolute year/month ID trajectory.
    refs=dep.dropna(subset=['FLIGHT_ID']).groupby('day').FLIGHT_ID.agg(['median','min','max','count'])
    day=d.SCHED_TIME_UTC.dt.normalize();o=pd.DataFrame({'MVT_ID':d.MVT_ID})
    med=day.map(refs['median']);span=(day.map(refs['max'])-day.map(refs['min'])).replace(0,np.nan)
    o['id_relative_day_median']=((d.FLIGHT_ID-med)/span).astype('float32')
    o['id_relative_day_range']=((d.FLIGHT_ID-day.map(refs['min']))/span).astype('float32')
    # Same-airport ranking is transductive but completely label-free.
    for group,name in [(day,'day'),(d.SCHED_TIME_UTC.dt.floor('6h'),'sixhour')]:
        ir=d.groupby(group).FLIGHT_ID.rank(pct=True)
        sr=d.groupby(group).SCHED_TIME_UTC.rank(pct=True)
        tr=d.groupby(group).MVT_TIME_UTC.rank(pct=True)
        o['id_'+name+'_rank_minus_sched']=(ir-sr).astype('float32')
        o['id_'+name+'_rank_minus_take']=(ir-tr).astype('float32')
    # Infer a robust local NM creation-time reference from nearby NM IDs.
    q=dep.dropna(subset=['FLIGHT_ID','LOBT_f']).copy();q['bin']=(q.FLIGHT_ID//500).astype('int64');q['l_sec']=seconds(q.LOBT_f)
    tab=q.groupby('bin').l_sec.median().sort_index();b=(d.FLIGHT_ID//500).fillna(-1).astype('int64')
    ref=b.map(tab);o['id_lobt_age']=(seconds(d.LOBT_f)-ref).astype('float32');o['id_sched_age']=(seconds(d.SCHED_TIME_UTC)-ref).astype('float32')
    r=a[(a.PHASE=='ARR')&a.FLIGHT_ID.notna()].copy();assert not r.FLIGHT_ID.duplicated().any()
    z=d.merge(r,on='FLIGHT_ID',how='left',suffixes=('_d','_a'),validate='many_to_one')
    valid=z.MVT_ID_a.notna()&z.ADEP_d.eq(z.ADEP_a)&z.ADES_d.eq(z.ADES_a)&((z.MVT_TIME_UTC_a-z.MVT_TIME_UTC_d).dt.total_seconds().between(0,86400))
    bs=(z.BLOCK_TIME_UTC_a-z.SCHED_TIME_UTC_a).dt.total_seconds();taxi=(z.BLOCK_TIME_UTC_a-z.MVT_TIME_UTC_a).dt.total_seconds()
    o['dest_arr_found']=valid.astype('int8');o['dest_arr_copy']=(bs.abs()<=6).where(valid).astype('float32');o['dest_arr_block_sched']=bs.where(valid).astype('float32');o['dest_arr_taxi']=taxi.where(valid).astype('float32')
    o['dest_arr_same_flight']=z.FLIGHT_d.eq(z.FLIGHT_a).where(valid).astype('float32');o['dest_arr_same_type']=z.AIRCRAFT_TYPE_d.eq(z.AIRCRAFT_TYPE_a).where(valid).astype('float32')
    for c,name in [('ARVT_3_f','arvt'),('AOBT_3_f','aobt'),('LOBT_f','lobt')]:
        o['dest_arr_'+name+'_time_mismatch']=(z[c+'_d']-z[c+'_a']).dt.total_seconds().where(valid).astype('float32')
    o['dest_arr_arvt_block']=(z.ARVT_3_f_a-z.BLOCK_TIME_UTC_a).dt.total_seconds().where(valid).astype('float32')
    o['dest_arr_schedule_flight_duration']=(z.SCHED_TIME_UTC_a-z.SCHED_TIME_UTC_d).dt.total_seconds().where(valid).astype('float32')
    o['dest_arr_landing_delay']=(z.MVT_TIME_UTC_a-z.SCHED_TIME_UTC_a).dt.total_seconds().where(valid).astype('float32')
    # Fallbacks matter when both the NM plan and AODB aircraft type are absent.
    ac=pd.read_parquet(ADSB,columns=['MVT_ID','actype','match_cs','prev_landing'])
    dd=d.merge(ac,on='MVT_ID',validate='one_to_one');dd['airline']=dd.FLIGHT.astype(str).str[:3]
    dd['take_sec']=seconds(dd.MVT_TIME_UTC);dd['sched_sec']=seconds(dd.SCHED_TIME_UTC)
    arr=pd.read_parquet('rome_arrival_context.parquet')
    o=pd.concat([o,arrival_link(dd,arr,dd.MVT_TIME_UTC,['STAND','airline'],'fallback_stand_arr',172800,True)],axis=1)
    dd['AIRCRAFT_TYPE']=dd.AIRCRAFT_TYPE.astype(object).where(dd.AIRCRAFT_TYPE.notna(),dd.actype)
    o['fallback_ads_type_available']=dd.actype.notna().astype('int8')
    o['fallback_ads_type']=dd.actype.astype('category')
    o=pd.concat([o,arrival_link(dd,arr,pd.to_datetime(dd.prev_landing,unit='s'),['airline','AIRCRAFT_TYPE'],'tail_arr',900).add_prefix('fallback_')],axis=1)
    o=o.drop(columns=['fallback_MVT_ID'],errors='ignore')
    for p in ['fallback_stand_arr','fallback_tail_arr']:
        o[p+'_copy_x_negative_turn']=o[p+'_arr_copy']*o[p+'_sched_before_inblock']
        o[p+'_copy_x_arr_delay']=o[p+'_arr_copy']*o[p+'_arr_delay']
    # Callsign shape / ADS-B identity consistency, no departure labels.
    fl=d.FLIGHT.astype(str).fillna('');suffix=fl.str[3:]
    o['callsign_suffix_len']=suffix.str.len().astype('int8')
    o['callsign_prefix_repeat1']=suffix.str[:1].eq(fl.str[2:3]).astype('int8')
    o['callsign_prefix_repeat2']=suffix.str[:2].eq(fl.str[1:3]).astype('int8')
    o['callsign_suffix_numeric']=suffix.str.fullmatch(r'\d+').fillna(False).astype('int8')
    o['callsign_digit_count']=suffix.str.count(r'\d').astype('int8')
    o['callsign_letter_count']=suffix.str.count(r'[A-Za-z]').astype('int8')
    o.to_parquet('rome_extra_raw_features.parquet',index=False)
    Path('extra_feature_audit.json').write_text(json.dumps({'rows':len(o),'outbound_arr_matches':int(valid.sum()),'outbound_arr_match_rate':float(valid.mean()),'includes_future_arrivals':True,'departure_labels_used':False},indent=2))
    print(o.shape,valid.mean())
if __name__=='__main__':main()

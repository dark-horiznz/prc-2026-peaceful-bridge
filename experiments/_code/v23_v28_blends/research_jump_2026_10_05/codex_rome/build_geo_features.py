#!/usr/bin/env python3
"""Learn stand geography from label-free ADS-B evidence; no external map used."""
import numpy as np,pandas as pd
from sklearn.cluster import KMeans
from build_rome_features import ALL

def main():
    r=pd.read_parquet('rome_candidate_raw_features.parquet');a=pd.read_parquet(ALL,columns=['MVT_ID','STAND','PHASE','ADEP']);a=a[(a.PHASE=='DEP')&(a.ADEP=='LIRF')]
    d=r.merge(a[['MVT_ID','STAND']],on='MVT_ID',validate='one_to_one');d['STAND']=d.STAND.astype(str)
    valid=d.ads_stand_lat.between(41.75,41.85)&d.ads_stand_lon.between(12.20,12.35)&d.ads_match_cs.eq(1)
    train=valid&d.split.eq('train')
    lat0=41.8;scale=np.array([111320,111320*np.cos(np.radians(lat0))])
    profile=d[train].groupby('STAND',observed=True).agg(lat=('ads_stand_lat','median'),lon=('ads_stand_lon','median'),n=('MVT_ID','size'))
    o=pd.DataFrame({'MVT_ID':d.MVT_ID});el=d.STAND.map(profile.lat);eo=d.STAND.map(profile.lon)
    dx=(d.ads_stand_lat-el)*scale[0];dy=(d.ads_stand_lon-eo)*scale[1]
    o['geo_stand_record_distance']=np.sqrt(dx*dx+dy*dy).where(valid).astype('float32');o['geo_stand_reference_count']=d.STAND.map(profile.n).astype('float32')
    o['geo_lat_offset']=dx.where(valid).astype('float32');o['geo_lon_offset']=dy.where(valid).astype('float32')
    points=d.loc[train,['ads_stand_lat','ads_stand_lon']].to_numpy()*scale
    km=KMeans(n_clusters=12,random_state=29,n_init=10).fit(points)
    predicted=np.full(len(d),-1);predicted[valid]=km.predict(d.loc[valid,['ads_stand_lat','ads_stand_lon']].to_numpy()*scale)
    expected=np.full(len(d),-1);known=el.notna()&eo.notna();expected[known]=km.predict(np.column_stack([el[known],eo[known]])*scale)
    o['geo_actual_zone']=pd.Categorical(predicted.astype(str));o['geo_recorded_zone']=pd.Categorical(expected.astype(str));o['geo_zone_mismatch']=(predicted!=expected).astype('int8')
    o['geo_valid']=valid.astype('int8');o.to_parquet('rome_geo_raw_features.parquet',index=False)
    print('reference stands',len(profile),'valid',valid.mean(),'large_mismatch',(o.geo_stand_record_distance>500).mean())
if __name__=='__main__':main()

"""Label-free fixed-window raw movement sequences, streamed one day at a time.

Own implementation. Original source: ADSB.lol contributors, ODbL 1.0.
Only matched flight identity, supplied takeoff time and public trace points enter.
"""
import os
for task_env in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[task_env]='2'
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq,json,time,argparse,gc,hashlib

HERE=Path(__file__).resolve().parent
CACHE=Path('<scratch>')
POINTS=CACHE/'all_v2'
INDEX=HERE.parents[1]/'research_brainstorm_2026_10_07/codex_regime/departure_index.parquet'
ARP={'EDDF':(50.0333,8.5706),'EDDM':(48.3538,11.7861),'EGLL':(51.4700,-.4543),
     'EHAM':(52.3086,4.7639),'LEBL':(41.2971,2.0785),'LEMD':(40.4719,-3.5626),
     'LFPG':(49.0097,2.5479),'LIRF':(41.8003,12.2389),'LTFM':(41.2753,28.7519),'LSZH':(47.4647,8.5492)}
APTS=sorted(ARP);ACODE={a:i for i,a in enumerate(APTS)}
EDGES=np.concatenate([np.arange(-7200,-3600,300),np.arange(-3600,-1800,75),np.arange(-1800,1,30)]).astype('float64')
assert len(EDGES)==97
DTYPE=np.dtype([('key','u4'),('ts','f8'),('lat','f4'),('lon','f4'),('alt','f4'),('gs','f4'),('track','f4')])

def load_day(day):
    path=POINTS/f'adsb_{day}.parquet'
    if not path.exists():return np.empty(0,dtype=DTYPE)
    t=pq.read_table(path,columns=['hex','airport','ts','lat','lon','alt','gs','track'],use_threads=False).to_pandas()
    h=t.hex.astype('category');a=t.airport.astype('category')
    # A tilde marks a non-ICAO address. Preserve its distinct namespace;
    # never collide it with an otherwise identical real aircraft hex.
    hc=np.array([int(str(c).lstrip('~'),16)+(1<<24 if str(c).startswith('~') else 0)
                 for c in h.cat.categories],dtype='uint32')
    ac=np.array([ACODE.get(str(c),15) for c in a.cat.categories],dtype='uint32')
    out=np.empty(len(t),dtype=DTYPE)
    out['key']=(hc[h.cat.codes.to_numpy()]<<4)+ac[a.cat.codes.to_numpy()]
    for c in DTYPE.names[1:]:out[c]=t[c].to_numpy()
    return out

def representation(p,mv,apt):
    rel=p['ts']-mv;b=np.searchsorted(EDGES,rel,side='right')-1
    keep=(b>=0)&(b<96)&np.isfinite(p['lat'])&np.isfinite(p['lon'])
    p=p[keep];b=b[keep];rel=rel[keep]
    out=np.zeros((10,96),dtype='float32')
    if not len(p):return out,0,0
    count=np.bincount(b,minlength=96);nz=count>0
    out[0]=nz;out[8]=np.log1p(count)/5
    mean=lambda x:np.divide(np.bincount(b,weights=np.nan_to_num(x),minlength=96),count,out=np.zeros(96),where=nz)
    lat,lon=ARP[apt]
    out[1]=np.clip(mean(p['gs'])/40,0,5)
    out[2]=np.clip(mean((p['lat']-lat)*111320)/10000,-2,2)
    out[3]=np.clip(mean((p['lon']-lon)*111320*np.cos(np.radians(lat)))/10000,-2,2)
    tr=np.radians(p['track']);out[4]=mean(np.sin(tr));out[5]=mean(np.cos(tr))
    out[6]=mean((p['alt']==-1)|(p['gs']<40));out[7]=np.clip(mean(p['alt'])/4000,-.01,1)
    last=np.full(96,-np.inf);np.maximum.at(last,b,rel)
    out[9,nz]=np.clip((EDGES[1:][nz]-last[nz])/np.diff(EDGES)[nz],0,1)
    return out,len(p),int(nz.sum())

def main(split,limit_days):
    protocol=json.loads((HERE/'protocol.json').read_text())
    meta_path=HERE/f'matches_{split}.parquet'
    if meta_path.exists():m=pd.read_parquet(meta_path)
    else:
        f=pd.read_parquet(CACHE/'features_425_v2.parquet',columns=['MVT_ID','hex','day','split','mvt_ts','t_takeoff','partial','match_cs','n_pts'])
        f=f[(f.split==split)&f.hex.notna()].copy()
        idx=pd.read_parquet(INDEX,columns=['MVT_ID','apt','t','month']).set_index('MVT_ID').reindex(f.MVT_ID)
        f['apt']=idx.apt.to_numpy();f['month']=idx.month.to_numpy()
        assert np.max(abs(f.mvt_ts.to_numpy()-idx.t.to_numpy()))<1e-5
        f['key']=(np.array([int(h,16) for h in f.hex],dtype='uint32')<<4)+f.apt.map(ACODE).to_numpy(dtype='uint32')
        f=f.sort_values(['day','MVT_ID']).reset_index(drop=True);f['seq_row']=np.arange(len(f),dtype='int32')
        f.to_parquet(meta_path,index=False);m=f
    path=HERE/f'sequences_{split}.npy';shape=(len(m),10,96)
    seq=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype='float16',shape=shape)
    status_path=HERE/f'sequence_status_{split}.json';status=json.loads(status_path.read_text()) if status_path.exists() else {'days':{},'source':'ADSB.lol contributors, ODbL1.0','channels':protocol['point_channels'],'shape':list(shape),'raw_points_rows':sum(pq.ParquetFile(p).metadata.num_rows for p in POINTS.glob('*.parquet')),'raw_files':len(list(POINTS.glob('*.parquet')))}
    count_path=HERE/f'point_counts_{split}.npy'
    counts=np.lib.format.open_memmap(count_path,mode='r+' if count_path.exists() else 'w+',dtype='int16',shape=(len(m),2))
    processed=0;t0=time.monotonic();previous=None;previous_day=None;manual=[]
    for day,d in m.groupby('day',sort=True):
        if day in status['days']:continue
        t=time.monotonic();dt=pd.Timestamp(day);prevday=str((dt-pd.Timedelta('1D')).date());mv0=dt.timestamp()
        if previous is None or previous_day!=prevday:previous=load_day(prevday)
        current=load_day(day);tail=previous[previous['ts']>=mv0-7200]
        pts=np.concatenate([tail,current]);order=np.lexsort((pts['ts'],pts['key']));pts=pts[order]
        starts=np.searchsorted(pts['key'],d.key.to_numpy(),side='left');ends=np.searchsorted(pts['key'],d.key.to_numpy(),side='right')
        day_n=0;valid=0
        for row,a,z in zip(d.itertuples(index=False),starts,ends):
            track=pts[a:z];times=track['ts'];u,v=np.searchsorted(times,[row.mvt_ts-7200,row.mvt_ts],side='left')
            p=track[u:v];out,n,nb=representation(p,row.mvt_ts,row.apt)
            seq[row.seq_row]=out.astype('float16');counts[row.seq_row]=[min(n,32767),nb]
            valid+=n>=12 and nb>=4;day_n+=n
            if len(manual)<2 and np.isfinite(row.t_takeoff) and len(p):
                manual.append({'MVT_ID':int(row.MVT_ID),'hex':row.hex,'airport':row.apt,'mvt_unix_seconds':row.mvt_ts,'matched_takeoff_unix_seconds':row.t_takeoff,'first_point_ts_seconds':float(p['ts'][0]),'last_point_ts_seconds':float(p['ts'][-1]),'first_point_utc':str(pd.Timestamp(p['ts'][0],unit='s',tz='UTC')),'first_point_lat':float(p['lat'][0]),'first_point_lon':float(p['lon'][0]),'window_assertion':bool(p['ts'][0]>=row.mvt_ts-7200 and p['ts'][-1]<row.mvt_ts)})
        seq.flush();counts.flush();status['days'][day]={'matched_rows':len(d),'usable_rows':int(valid),'selected_points':int(day_n),'raw_rows':len(current),'seconds':round(time.monotonic()-t,2)}
        status['elapsed_this_run_seconds']=round(time.monotonic()-t0,2)
        if manual:status['timestamp_manual_checks']=manual
        status_path.write_text(json.dumps(status,indent=2))
        print('DAY',day,len(d),'valid',valid,'seconds',round(time.monotonic()-t,1),flush=True)
        previous=current;previous_day=day;del pts,order,tail;gc.collect();processed+=1
        if limit_days and processed>=limit_days:break
    print('Completed days',len(status['days']),'of',m.day.nunique(),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--split',choices=['train','rank'],default='train');a.add_argument('--limit-days',type=int,default=0);args=a.parse_args();main(args.split,args.limit_days)

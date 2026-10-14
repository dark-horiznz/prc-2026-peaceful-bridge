"""Build label-free regime blocks for every 2025/2026 departure.

Departure BLOCK_TIME and TAXITIME are never loaded. ARR-only block timestamps
are permitted. Full movement context, including future movements, is available.
Every output has unique MVT_ID plus float32 feature columns.
"""
from config import *
import argparse,gc,json,time,resource,sys
import numpy as np,pandas as pd,pyarrow as pa
pa.set_cpu_count(4);pa.set_io_thread_count(2)

def log(s):print(time.strftime('%H:%M:%S'),s,flush=True)
def div(x,y):return np.divide(x,y,out=np.full(np.shape(x),np.nan),where=y>0)
def strs(s):return s.astype('string').fillna('NA')
def load():
    cols=['MVT_ID','PHASE','ADEP','ADES','MVT_TIME_UTC','SCHED_TIME_UTC','RUNWAY','STAND','WK_TBL_CAT_f','LOBT_f','IOBT_f','EOBT_1_f','AOBT_3_f','split']
    m=pd.read_parquet(ALL,columns=cols)
    d=m[m.PHASE=='DEP'].copy().reset_index(drop=True);a=m[m.PHASE=='ARR'].copy().reset_index(drop=True)
    del m;gc.collect()
    b=pd.read_parquet(ALL,columns=['MVT_ID','BLOCK_TIME_UTC'],filters=[('PHASE','==','ARR')])
    a=a.merge(b,on='MVT_ID',validate='one_to_one');del b
    for f,apt in [(d,'ADEP'),(a,'ADES')]:
        f['apt']=strs(f[apt]);f['rw']=strs(f.RUNWAY);f['area']=strs(f.STAND).str[:2]
        f['t']=sec(f.MVT_TIME_UTC);f['s']=sec(f.SCHED_TIME_UTC)
        f['heavy']=f.WK_TBL_CAT_f.isin(['H','J']).astype('float32')
    a['ib']=sec(a.BLOCK_TIME_UTC);a['taxi']=a.ib-a.t
    # Only plausible arrival intervals contribute ground-time anomaly state.
    a.loc[(a.taxi<0)|(a.taxi>7200),'taxi']=np.nan
    for c in ['LOBT','IOBT','EOBT_1','AOBT_3']:d[c]=sec(d[c+'_f'])
    meta=d[['MVT_ID','apt','split','t','s']].copy()
    meta['month']=d.MVT_TIME_UTC.dt.month.astype('int8')
    meta.to_parquet(ROOT/'departure_index.parquet',index=False)
    assert d.MVT_ID.is_unique and len(d)==2429888
    log(f'Loaded {len(d)} departures; {len(a)} arrivals')
    return d,a
def save(d,out,name):
    f=pd.DataFrame({k:np.asarray(v,dtype='float32') for k,v in out.items()})
    f=f.replace([np.inf,-np.inf],np.nan);f.insert(0,'MVT_ID',d.MVT_ID.to_numpy())
    f.to_parquet(ROOT/f'features_{name}.parquet',index=False)
    pd.DataFrame({'feature':list(out),'missing_rate':f.iloc[:,1:].isna().mean().values,'std':f.iloc[:,1:].std().values}).to_csv(ROOT/f'profile_{name}.csv',index=False)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1e9 if sys.platform=='darwin' else 1e6)
    log(f'{name}: {len(out)} features saved; peak RSS {peak:.2f} GB');assert peak<9
def count(t,lo,hi):
    tt=np.sort(np.asarray(t)[np.isfinite(t)])
    return np.searchsorted(tt,hi,side='left')-np.searchsorted(tt,lo,side='left')
def stats(t,v,lo,hi):
    valid=np.isfinite(t)&np.isfinite(v);order=np.argsort(t[valid]);tt=t[valid][order];vv=v[valid][order]
    l=np.searchsorted(tt,lo,side='left');h=np.searchsorted(tt,hi,side='left');n=h-l
    cs=np.r_[0,np.cumsum(vv)];cq=np.r_[0,np.cumsum(vv*vv)]
    mean=div(cs[h]-cs[l],n);sd=np.sqrt(np.maximum(0,div(cq[h]-cq[l],n)-mean**2))
    return n,mean,sd
def state(d,a):
    """Demand minus realised service, persistent daily backlog and NM outages."""
    out={};n=len(d)
    def put(k,ix,x):
        if k not in out:out[k]=np.full(n,np.nan,'float32')
        out[k][ix]=x
    for apt,ix in d.groupby('apt',sort=False).indices.items():
        q=d.t.to_numpy()[ix];dd=d.iloc[ix];aa=a[a.apt==apt];t=dd.t.to_numpy();s=dd.s.to_numpy()
        e=dd.EOBT_1.to_numpy();i=dd.IOBT.to_numpy();l=dd.LOBT.to_numpy()
        demand=np.where(np.isfinite(e),e,np.where(np.isfinite(i),i,np.where(np.isfinite(l),l,s)))
        for h in [.5,1,2,4,6]:
            w=h*3600;label=f'{int(h*60)}m'
            for side,lo,hi in [('past',q-w,q),('future',q,q+w)]:
                # Demand is shifted by 15 min to represent nominal taxi service.
                due=count(demand+900,lo,hi);done=count(t,lo,hi)
                put(f'deficit_{side}_{label}',ix,due-done)
                put(f'service_ratio_{side}_{label}',ix,div(done,due+1))
            if h>=2:put(f'service_imbalance_{label}',ix,count(t,q,q+w)-count(t,q-w,q))
        for source,label in [(demand,'nm'),(s,'sched')]:
            # Number ready by q-15m but not yet taken off: complete-context pending demand.
            order=np.argsort(source);valid=np.isfinite(source)&np.isfinite(t)
            st=source[valid];tt=t[valid];keep=tt>st+900
            pending=count(st[keep]+900,np.full(len(q),-np.inf),q)-count(tt[keep],np.full(len(q),-np.inf),q)
            put(f'pending_{label}',ix,pending)
            for h in [2,6]:
                put(f'pending_growth_{label}_{h}h',ix,pending-(count(st[keep]+900,np.full(len(q),-np.inf),q-h*3600)-count(tt[keep],np.full(len(q),-np.inf),q-h*3600)))
        # New aggregates: long-horizon level, median/tail, leading recovery, missing-NM share.
        ev=pd.DataFrame({'t':pd.to_datetime(t,unit='s'),'delay':np.clip(t-s,-7200,21600),'e_delay':np.clip(t-e,-3600,21600),'missing':~np.isfinite(l),'heavy':dd.heavy.to_numpy()}).sort_values('t').set_index('t')
        g=ev.resample('15min').agg({'delay':['median',lambda x:x.quantile(.9)],'e_delay':'median','missing':'mean','heavy':'mean'})
        g.columns=['delay_med','delay_p90','e_delay_med','nm_missing','heavy_share'];g=g.reindex(pd.date_range(g.index.min(),g.index.max(),freq='15min'))
        grid=g.index.to_numpy(dtype='datetime64[ns]').astype('int64')/1e9;pos=np.clip(np.searchsorted(grid,q,side='right')-1,0,len(grid)-1)
        for h in [1,6,12]:
            past=g.rolling(h*4,min_periods=1).mean().shift(1)
            future=g.iloc[::-1].rolling(h*4,min_periods=1).mean().iloc[::-1].shift(-1)
            for k in g:
                # 1h mean NM state repeats prior research; only median/tail/outage/heavy retained.
                put(f'state_{k}_past{h}h',ix,past[k].to_numpy()[pos]);put(f'state_{k}_future{h}h',ix,future[k].to_numpy()[pos])
        day=np.floor(q/86400).astype('int64');daycounts=pd.Series(day).value_counts();load=pd.Series(day).map(daycounts).to_numpy()
        typical=np.median(daycounts.values);put('day_load_ratio',ix,load/typical)
        sched_day=np.floor(demand/86400);sn=pd.Series(sched_day).value_counts();put('day_sched_minus_realised',ix,pd.Series(day).map(sn).fillna(0).to_numpy()-load)
        # Physical per-runway deficit, above the already-used local takeoff counts.
        for rw,jx in dd.groupby('rw',sort=False).indices.items():
            ids=ix[jx];rt=t[jx];rd=demand[jx]
            for h in [1,2,4]:
                put(f'runway_deficit_past{h}h',ids,count(rd+900,rt-h*3600,rt)-count(rt,rt-h*3600,rt))
        log(f'state {apt}')
    save(d,out,'throughput')

def configuration(d,a):
    out={};n=len(d)
    def put(k,ix,x):
        if k not in out:out[k]=np.full(n,np.nan,'float32')
        out[k][ix]=x
    for apt,ix in d.groupby('apt',sort=False).indices.items():
        q=d.t.to_numpy()[ix];own=d.rw.to_numpy()[ix]
        for phase,src in [('dep',d.iloc[ix]),('arr',a[a.apt==apt])]:
            ev=src[src.rw!='NA'];start=np.floor(q.min()/300)*300;end=np.ceil(q.max()/300)*300+300;grid=np.arange(start,end,300)
            rws=sorted(ev.rw.unique());mix=[]
            for rw in rws:mix.append(count(ev.loc[ev.rw==rw,'t'].to_numpy(),grid-3600,grid))
            if not mix:continue
            c=np.stack(mix,axis=1);total=c.sum(1);p=div(c,total[:,None]);p=np.nan_to_num(p)
            future=np.stack([count(ev.loc[ev.rw==rw,'t'].to_numpy(),grid,grid+3600) for rw in rws],axis=1);fp=div(future,future.sum(1)[:,None]);fp=np.nan_to_num(fp)
            # Set = runways with >=25% share; require >=5 movements and 15 min persistence.
            bits=(p>=.25)&(total[:,None]>=5);codes=(bits*np.power(2,np.arange(len(rws)))).sum(1).astype('int64')
            rawchanges=np.r_[True,codes[1:]!=codes[:-1]];starts=np.flatnonzero(rawchanges);ends=np.r_[starts[1:],len(grid)]
            stable=codes.copy();last=0
            for st,en in zip(starts,ends):
                if en-st>=3 and codes[st]>0:last=codes[st]
                stable[st:en]=last
            change=np.r_[False,stable[1:]!=stable[:-1]];lastchange=np.maximum.accumulate(np.where(change,np.arange(len(grid)),-1))
            nextchange=np.minimum.accumulate(np.where(change,np.arange(len(grid)),len(grid))[::-1])[::-1]
            pos=np.clip(np.searchsorted(grid,q,side='right')-1,0,len(grid)-1)
            values={'mix_turnover_1h':np.abs(p-fp).sum(1)/2,'mix_turnover_3h':np.abs(p-np.vstack([p[:1].repeat(36,axis=0),p[:-36]])[:len(p)]).sum(1)/2,
                    'active_runways':(p>=.1).sum(1),'dominant_share':p.max(1),'entropy':-(p*np.log(np.maximum(p,1e-9))).sum(1),
                    'mins_since_config_change':np.where(lastchange>=0,(np.arange(len(grid))-lastchange)*5,np.nan),
                    'mins_until_config_change':np.where(nextchange<len(grid),(nextchange-np.arange(len(grid)))*5,np.nan)}
            cum=np.r_[0,np.cumsum(change)]
            for h in [1,3,6]:values[f'config_changes_{h}h']=cum[np.arange(len(grid))+1]-cum[np.maximum(0,np.arange(len(grid))+1-h*12)]
            for k,v in values.items():put(f'{phase}_{k}',ix,v[pos])
            if phase=='dep':
                share=np.full(len(q),np.nan);fshare=share.copy()
                for j,rw in enumerate(rws):
                    mask=own==rw;share[mask]=p[pos[mask],j];fshare[mask]=fp[pos[mask],j]
                put('own_runway_share_past1h',ix,share);put('own_runway_share_future1h',ix,fshare);put('own_runway_share_change',ix,fshare-share)
                # Movement count since last stable configuration change.
                change_t=np.where(lastchange[pos]>=0,grid[np.maximum(lastchange[pos],0)],np.nan)
                put('departures_since_config_change',ix,np.where(np.isfinite(change_t),count(src.t.to_numpy(),change_t,q),np.nan))
        log(f'configuration {apt}')
    save(d,out,'configuration')

def weather(d,a):
    n=len(d);out={}
    def put(k,ix,x):
        if k not in out:out[k]=np.full(n,np.nan,'float32')
        out[k][ix]=x
    for apt,ix in d.groupby('apt',sort=False).indices.items():
        w=pd.read_csv(WEATHER/f'{apt}.csv',na_values=['M']);w['valid']=pd.to_datetime(w.valid,utc=True).dt.tz_localize(None)
        w=w.drop_duplicates('valid',keep='last').sort_values('valid').set_index('valid')
        code=w.wxcodes.fillna('');tmp=pd.to_numeric(w.tmpf,errors='coerce');temp=(tmp-32)*5/9
        vis=pd.to_numeric(w.vsby,errors='coerce')*1609.344
        ceiling=pd.concat([pd.to_numeric(w[c],errors='coerce').where(w['skyc'+c[-1]].isin(['BKN','OVC','VV'])) for c in ['skyl1','skyl2','skyl3']],axis=1).min(axis=1)
        signals=pd.DataFrame({'snow':code.str.contains('SN|SG|PL',regex=True).astype(float),'freezing':code.str.contains('FZ').astype(float),'ts':code.str.contains('TS').astype(float),
            'rain':code.str.contains('RA|DZ',regex=True).astype(float),'cold_wet_degree':np.maximum(0,2-temp)*code.str.contains('RA|DZ|SN|SG|PL').astype(float),
            'lowvis':((vis<600)|(ceiling<200)).astype(float),'deice':((temp<=2)&code.str.contains('RA|SN|DZ|SG|PL')).astype(float),'belowzero':(temp<=0).astype(float),
            'temp':temp,'gust':pd.to_numeric(w.gust,errors='coerce').fillna(pd.to_numeric(w.sknt,errors='coerce')),
            'wind_u':np.sin(pd.to_numeric(w.drct,errors='coerce')*np.pi/180)*pd.to_numeric(w.sknt,errors='coerce'),
            'wind_v':np.cos(pd.to_numeric(w.drct,errors='coerce')*np.pi/180)*pd.to_numeric(w.sknt,errors='coerce')})
        g=signals.resample('30min',label='right',closed='right').last().ffill(limit=3)
        grid=g.index.to_numpy(dtype='datetime64[ns]').astype('int64')/1e9;q=d.t.to_numpy()[ix];pos=np.searchsorted(grid,q,side='right')-1;valid=(pos>=0)&(q-grid[np.clip(pos,0,len(grid)-1)]<=7200);pos=np.clip(pos,0,len(grid)-1)
        for h in [6,12,24]:
            for k in ['snow','freezing','ts','lowvis','deice','belowzero','rain','cold_wet_degree']:
                exposure=g[k].rolling(h*2,min_periods=1).sum()*.5
                put(f'wx_{k}_hours_{h}h',ix,np.where(valid,exposure.to_numpy()[pos],np.nan))
            for k in ['temp','gust']:
                lo=g[k].rolling(h*2,min_periods=1).min();hi=g[k].rolling(h*2,min_periods=1).max()
                put(f'wx_{k}_range_{h}h',ix,(hi-lo).to_numpy()[pos])
        for k in ['snow','freezing','ts','lowvis','deice','belowzero']:
            on=g[k].fillna(0).to_numpy()>0;starts=on&~np.r_[False,on[:-1]];st=np.maximum.accumulate(np.where(starts,np.arange(len(g)),-1));laston=np.maximum.accumulate(np.where(on,np.arange(len(g)),-1))
            age=np.where(on&(st>=0),(np.arange(len(g))-st)*.5,np.nan);since=np.where(laston>=0,(np.arange(len(g))-laston)*.5,np.nan)
            put(f'wx_{k}_current_spell_hours',ix,age[pos]);put(f'wx_hours_since_{k}',ix,np.minimum(since[pos],168))
        for h in [3,6,12]:
            du=g.wind_u-g.wind_u.shift(h*2);dv=g.wind_v-g.wind_v.shift(h*2)
            put(f'wx_wind_vector_change_{h}h',ix,np.sqrt(du*du+dv*dv).to_numpy()[pos])
        # Hourly precip maxima prevent double-counting repeated half-hour totals.
        precip=pd.to_numeric(w.p01i,errors='coerce').clip(0,10).resample('1h',label='right',closed='right').max()
        pg=precip.index.to_numpy(dtype='datetime64[ns]').astype('int64')/1e9;pp=np.clip(np.searchsorted(pg,q,side='right')-1,0,len(pg)-1)
        for h in [6,12,24]:put(f'wx_precip_sum_{h}h',ix,precip.rolling(h,min_periods=1).sum().to_numpy()[pp])
        zero=(g.temp<=0).astype(float).where(g.temp.notna());cross=zero.diff().abs();put('wx_zero_crossings_24h',ix,cross.rolling(48,min_periods=1).sum().to_numpy()[pos])
        put('wx_coverage_24h',ix,g.temp.notna().rolling(48,min_periods=1).mean().to_numpy()[pos])
        log(f'weather {apt}')
    save(d,out,'weather')

def arrival_anomaly(d,a):
    n=len(d);out={}
    def put(k,ix,x):
        if k not in out:out[k]=np.full(n,np.nan,'float32')
        out[k][ix]=x
    for apt,ix in d.groupby('apt',sort=False).indices.items():
        aa=a[a.apt==apt].copy();hour=(aa.t%86400//3600).astype('int8');taxi=aa.taxi.to_numpy();norm=aa.groupby(hour,observed=True).taxi.agg(['median','std'])
        mu=hour.map(norm['median']).to_numpy();sd=hour.map(norm['std']).to_numpy();z=np.clip((taxi-mu)/np.maximum(sd,60),-5,10)
        q=d.t.to_numpy()[ix]
        for h in [1,3,6,12]:
            for side,lo,hi in [('past',q-h*3600,q),('future',q,q+h*3600)]:
                nn,mean,sdev=stats(aa.ib.to_numpy(),z,lo,hi)
                put(f'arr_z_{side}{h}h_mean',ix,mean);put(f'arr_z_{side}{h}h_sd',ix,sdev)
                _,share,_=stats(aa.ib.to_numpy(),np.where(np.isfinite(z),(z>2).astype(float),np.nan),lo,hi)
                put(f'arr_z_{side}{h}h_tail_share',ix,share)
        # Airport-hour baseline uses arrivals only, covariates from both years; no dep label.
        for area,jx in d.iloc[ix].groupby('area',sort=False).indices.items():
            ids=ix[jx];aq=d.t.to_numpy()[ids];ar=aa[aa.area==area]
            for h in [1,3]:
                nn,mean,_=stats(ar.ib.to_numpy(),np.clip(ar.taxi.to_numpy(),0,7200),aq-h*3600,aq+h*3600)
                put(f'area_arr_taxi_z_{h}h',ids,(mean-np.nanmedian(ar.taxi))/max(np.nanstd(ar.taxi),60))
                put(f'area_blockin_imbalance_{h}h',ids,count(ar.ib.to_numpy(),aq,aq+h*3600)-count(ar.ib.to_numpy(),aq-h*3600,aq))
        log(f'arrival_anomaly {apt}')
    save(d,out,'arrival_anomaly')

def cross_airport(d,a):
    # Indicators aggregate observable departures and arrival ground intervals at other airports.
    groups={'LFPG':['EGLL','EHAM'],'EGLL':['LFPG','EHAM'],'EHAM':['LFPG','EGLL'],'EDDF':['EDDM','LSZH'],'EDDM':['EDDF','LSZH'],'LSZH':['EDDF','EDDM'],
            'LEMD':['LEBL'],'LEBL':['LEMD'],'LTFM':['LFPG','EGLL','EHAM'],'LIRF':['LEMD','LEBL']}
    out={};n=len(d)
    for k in ['dep_delay_mean','dep_delay_tail','arr_taxi_mean','nm_missing_share','service_deficit_2h']:
        for side in ['past','future']:out[f'network_{k}_{side}']=np.full(n,np.nan,'float32')
    for apt,ix in d.groupby('apt',sort=False).indices.items():
        q=d.t.to_numpy()[ix];vals={k:[] for k in out}
        for other in groups[apt]:
            dd=d[d.apt==other];aa=a[a.apt==other];dt=dd.t.to_numpy();delay=np.clip(dt-dd.s.to_numpy(),-7200,21600)
            nm=~np.isfinite(dd.LOBT.to_numpy());e=dd.EOBT_1.to_numpy();sched=np.where(np.isfinite(e),e,dd.s.to_numpy())
            for side,lo,hi in [('past',q-7200,q),('future',q,q+7200)]:
                _,mean,_=stats(dt,delay,lo,hi);vals[f'network_dep_delay_mean_{side}'].append(mean)
                _,share,_=stats(dt,(delay>3600).astype(float),lo,hi);vals[f'network_dep_delay_tail_{side}'].append(share)
                _,mean,_=stats(aa.ib.to_numpy(),aa.taxi.to_numpy(),lo,hi);vals[f'network_arr_taxi_mean_{side}'].append(mean)
                _,share,_=stats(dt,nm.astype(float),lo,hi);vals[f'network_nm_missing_share_{side}'].append(share)
                vals[f'network_service_deficit_2h_{side}'].append(count(sched+900,lo,hi)-count(dt,lo,hi))
        for k,v in vals.items():out[k][ix]=np.nanmean(v,axis=0)
        log(f'cross_airport {apt}')
    save(d,out,'cross_airport')

def closures(d,a):
    """Persistent service pauses and peak backlog, rather than own runway gaps."""
    n=len(d);out={}
    def put(k,ix,x):
        if k not in out:out[k]=np.full(n,np.nan,'float32')
        out[k][ix]=x
    for apt,ix in d.groupby('apt',sort=False).indices.items():
        dd=d.iloc[ix];aa=a[a.apt==apt];t=dd.t.to_numpy();q=t
        grid=np.arange(np.floor(q.min()/300)*300,np.ceil(q.max()/300)*300+300,300)
        pos=np.clip(np.searchsorted(grid,q,side='right')-1,0,len(grid)-1)
        tt=np.sort(t);p=np.searchsorted(tt,grid,side='left');previous=tt[np.maximum(p-1,0)]
        # No history across the unobserved Feb-Jun 2026 interval: it is not a closure.
        idle=np.where((p>0)&(grid-previous<=86400),np.minimum(grid-previous,21600)/60,np.nan)
        due=np.where(np.isfinite(dd.EOBT_1),dd.EOBT_1,np.where(np.isfinite(dd.IOBT),dd.IOBT,np.where(np.isfinite(dd.LOBT),dd.LOBT,dd.s))).astype(float)+900
        keep=np.isfinite(due)&(t>due)
        pending=count(due[keep],np.full(len(grid),-np.inf),grid)-count(t[keep],np.full(len(grid),-np.inf),grid)
        demand30=count(due,grid-900,grid+900);arr30=count(aa.t.to_numpy(),grid-900,grid+900)
        staffed_pause=(idle>10)&(demand30>=3);arr_continues=(idle>10)&(arr30>=2)
        # Hour-of-day expected throughput is learned only from movement covariates.
        done30=count(t,grid-900,grid+900);hour=(grid%86400//3600).astype(int)
        valid_day=pd.Series(np.floor(t/86400).astype(int)).unique();observed=np.isin(np.floor(grid/86400).astype(int),valid_day)
        typical=pd.Series(done30[observed]).groupby(hour[observed]).median();norm=pd.Series(hour).map(typical).to_numpy()
        deficit=np.maximum(norm-done30,0)
        frame=pd.DataFrame({'idle':idle,'demand_pause':staffed_pause.astype(float),'arr_pause':arr_continues.astype(float),'pending':pending,'capacity_deficit':deficit})
        frame.loc[~observed,:]=np.nan
        for h in [2,6,12,24]:
            roll=frame.rolling(h*12,min_periods=1)
            for k in ['idle','pending','capacity_deficit']:
                put(f'pause_{k}_max{h}h',ix,roll[k].max().to_numpy()[pos]);put(f'pause_{k}_mean{h}h',ix,roll[k].mean().to_numpy()[pos])
            for k in ['demand_pause','arr_pause']:put(f'pause_{k}_hours{h}h',ix,roll[k].sum().to_numpy()[pos]/12)
        # Complete-context leading recovery state; no targets are involved.
        for h in [2,6]:
            lead=frame.iloc[::-1].rolling(h*12,min_periods=1).mean().iloc[::-1]
            put(f'pause_future_pending_mean{h}h',ix,lead.pending.to_numpy()[pos])
            put(f'pause_future_idle_mean{h}h',ix,lead.idle.to_numpy()[pos])
        log(f'closures {apt}')
    save(d,out,'closures')

def wake_pair(d,a):
    """Next/current/previous departure wake pairs; prior-only wake history was studied."""
    n=len(d);out={};wake=d.WK_TBL_CAT_f.astype('string').map({'L':0,'M':1,'H':2,'J':3}).to_numpy(dtype=float,na_value=np.nan)
    for k in ['previous_wake','next_wake','previous_current_pair','current_next_pair','heavy_previous_and_current','heavy_current_and_next','next_wake_gap_ratio','next_heavy_share_1h','heavy_share_change_1h']:out['wake_'+k]=np.full(n,np.nan,'float32')
    for ix in d.groupby(['apt','rw'],sort=False).indices.values():
        if d.rw.iloc[ix[0]]=='NA':continue
        order=ix[np.argsort(d.t.to_numpy()[ix],kind='stable')];t=d.t.to_numpy()[order];w=wake[order]
        prev=np.searchsorted(t,t,side='left')-1;nxt=np.searchsorted(t,t,side='right');pv=np.clip(prev,0,len(t)-1);nv=np.clip(nxt,0,len(t)-1)
        wp=np.where(prev>=0,w[pv],np.nan);wn=np.where(nxt<len(t),w[nv],np.nan)
        vals={'previous_wake':wp,'next_wake':wn,'previous_current_pair':wp*4+w,'current_next_pair':w*4+wn,'heavy_previous_and_current':((wp>=2)&(w>=2)).astype(float),'heavy_current_and_next':((w>=2)&(wn>=2)).astype(float)}
        gaps=np.where(nxt<len(t),t[nv]-t,np.nan);pairs=w*4+wn;means=pd.DataFrame({'pair':pairs,'gap':gaps}).groupby('pair').gap.median();norm=pd.Series(pairs).map(means).to_numpy()
        vals['next_wake_gap_ratio']=gaps/np.maximum(norm,30)
        heavy=np.where(np.isfinite(w),(w>=2).astype(float),np.nan)
        _,past,_=stats(t,heavy,t-3600,t);_,future,_=stats(t,heavy,t+1e-3,t+3600)
        vals['next_heavy_share_1h']=future;vals['heavy_share_change_1h']=future-past
        for k,x in vals.items():out['wake_'+k][order]=x
    save(d,out,'wake_pair')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--families',nargs='+',default=['weather','configuration','throughput','arrival_anomaly','cross_airport']);args=ap.parse_args()
    d,a=load()
    funcs={'weather':weather,'configuration':configuration,'throughput':state,'arrival_anomaly':arrival_anomaly,'cross_airport':cross_airport,'closures':closures,'wake_pair':wake_pair}
    for name in args.families:
        funcs[name](d,a);gc.collect()

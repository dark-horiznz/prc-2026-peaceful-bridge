#!/usr/bin/env python3
"""Local, label-free features. Never reads departure block times or taxi labels.

Inputs are supplied local read-only parquet files. All outputs are in cwd.
Use the supplied venv; OMP/BLAS and LightGBM are capped at six threads.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k] = '2'  # leaves four CPU threads free for concurrent evaluation
import argparse, gc, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2)
pa.set_io_thread_count(2)

ALL = '<scratch>'
VAL = '<scratch>'
RANK = '<scratch>'
ADSB = '<scratch>'

def log(s): print(time.strftime('%H:%M:%S'), s, flush=True)
def sec(s):
    # Parquet timestamps have microsecond resolution: force ns before scaling.
    x=s.to_numpy(dtype='datetime64[ns]').astype('int64').astype('float64')/1e9
    x[s.isna().to_numpy()] = np.nan
    return x
def catstr(s): return s.astype('string').fillna('__NA__')
def codes(*s): return pd.factorize(pd.MultiIndex.from_arrays(s),sort=False)[0]
def safe_div(x,y): return np.divide(x,y,out=np.full(np.shape(x),np.nan,dtype=float),where=y>0)

def load():
    cols=['MVT_ID','PHASE','ADEP','ADES','MVT_TIME_UTC','SCHED_TIME_UTC','AIRCRAFT_TYPE','RUNWAY','STAND','WK_TBL_CAT_f','AIRCRAFT_OPERATOR_f','FLIGHT','CALLSIGN_f','LOBT_f','IOBT_f','EOBT_1_f','AOBT_3_f','split']
    m=pd.read_parquet(ALL,columns=cols)
    d=m.loc[m.PHASE=='DEP'].copy().reset_index(drop=True)
    a=m.loc[m.PHASE=='ARR'].copy().reset_index(drop=True)
    del m; gc.collect()
    # Read block timestamps ONLY for arrivals.
    blocks=pd.read_parquet(ALL,columns=['MVT_ID','BLOCK_TIME_UTC'],filters=[('PHASE','==','ARR')])
    a=a.merge(blocks,on='MVT_ID',validate='one_to_one',sort=False)
    del blocks
    p=pd.concat([pd.read_parquet(VAL,columns=['MVT_ID','final']).rename(columns={'final':'F'}),pd.read_parquet(RANK).rename(columns={'pred':'F'})],ignore_index=True)
    d=d.merge(p,on='MVT_ID',validate='one_to_one',sort=False)
    assert d.F.notna().all() and d.MVT_ID.is_unique and len(d)==2429888
    for frame,apt in [(d,'ADEP'),(a,'ADES')]:
        frame['apt']=catstr(frame[apt]);frame['t']=sec(frame.MVT_TIME_UTC);frame['s']=sec(frame.SCHED_TIME_UTC)
        frame['op']=catstr(frame.AIRCRAFT_OPERATOR_f)
        # Unknown operators must not be pooled into a fictitious airline.
        missing=frame['op'].eq('__NA__')
        frame.loc[missing,'op']='flight:'+catstr(frame.loc[missing,'FLIGHT']).str.extract(r'^([A-Z]+)',expand=False).fillna('__unknown__')
        frame['type']=catstr(frame.AIRCRAFT_TYPE)
        frame['rw']=catstr(frame.RUNWAY);frame['stand']=catstr(frame.STAND)
        frame['area']=frame['stand'].str[:2]
        frame['heavy']=frame.WK_TBL_CAT_f.isin(['H','J']).astype('float32')
    a['ib']=sec(a.BLOCK_TIME_UTC)
    d['b']=d.t-d.F
    d['winter']=d.MVT_TIME_UTC.dt.month.isin([11,12,1,2,3]).astype('float32')
    meta=d[['MVT_ID','apt','split','F']].copy()
    meta['month']=d.MVT_TIME_UTC.dt.month.astype('int8')
    meta.to_parquet('departure_index.parquet',index=False)
    profile={'departure_rows':len(d),'arrival_rows':len(a),'unique_ids':bool(d.MVT_ID.is_unique),'training_rows':int((d.split=='train').sum()),'rank_rows':int((d.split=='rank').sum()),'timestamp_units':'explicit nanosecond conversion; seconds UTC','departure_labels_read_by_features':False,'departure_blocks_read_by_features':False}
    Path('data_profile.json').write_text(json.dumps(profile,indent=2))
    return d,a

def save(d,features,name):
    f=pd.DataFrame({k:np.asarray(v,dtype='float32') for k,v in features.items()})
    f=f.replace([np.inf,-np.inf],np.nan)
    f.insert(0,'MVT_ID',d.MVT_ID.to_numpy())
    f.to_parquet(f'candidate_{name}.parquet',index=False)
    pd.DataFrame({'feature':f.columns[1:],'missing_rate':f.iloc[:,1:].isna().mean().values,'std':f.iloc[:,1:].std().values}).to_csv(f'profile_{name}.csv',index=False)
    log(f'{name}: saved {len(f)} rows, {len(features)} features')

def prefix_query(times, weights, q,side='right'):
    order=np.argsort(times,kind='stable');tt=times[order]
    pos=np.searchsorted(tt,q,side=side)
    w=np.asarray(weights)
    c=np.vstack([np.zeros((1,w.shape[1])),np.cumsum(w[order],axis=0)])
    return c[pos]

def occupancy(t,b,h,F,q):
    w=np.column_stack([np.ones(len(t)),h,F,b])
    return prefix_query(b,w,q)-prefix_query(t,w,q)

def earlier_push_later_takeoff(t,b,query_b=None):
    """For each flight, count other b_j < b_i with t_j > t_i; no labels."""
    n=len(t);sb=np.sort(b);rank=np.searchsorted(sb,b,side='left')
    query_rank=rank if query_b is None else np.searchsorted(sb,query_b,side='left')
    tree=np.zeros(n+1,dtype='int32');out=np.zeros(n,dtype='float32')
    order=np.argsort(-t,kind='stable')
    # Query equal-takeoff batches before inserting so ties are not later.
    edges=np.r_[0,np.flatnonzero(np.diff(t[order])!=0)+1,n]
    for l,r in zip(edges[:-1],edges[1:]):
        for j in order[l:r]:
            k=int(query_rank[j]);v=0
            while k>0: v+=tree[k];k-=k&-k
            out[j]=v
        for j in order[l:r]:
            k=int(rank[j])+1
            while k<=n: tree[k]+=1;k+=k&-k
    return out

def queue(d,a=None,name='queue',group_specs=None):
    log('Building predicted queue')
    n=len(d);out={}
    t,b,h,F=[d[x].to_numpy(float) for x in ['t','b','heavy','F']]
    for prefix,group in (group_specs or [('qapt',['apt']),('qrw',['apt','rw']),('qarea',['apt','area'])]):
        fields=['b_n','t_n','mid_n','b_heavy_share','t_heavy_share','b_mean_F','t_mean_F','b_mean_age','t_mean_age','remaining_before_me','cleared_ahead','arrived_during','net_growth','winter_b_n']
        for f in fields:out[f'{prefix}_{f}']=np.full(n,np.nan,dtype='float32')
        for idx in d.groupby(group,observed=True,sort=False).indices.values():
            tt,bb,hh,ff=t[idx],b[idx],h[idx],F[idx]
            qb=occupancy(tt,bb,hh,ff,bb)
            qt=occupancy(tt,bb,hh,ff,tt-1e-4)
            qm=occupancy(tt,bb,hh,ff,(tt+bb)/2)
            self_active=(ff>0).astype(float)
            own=np.column_stack([self_active,hh*self_active,ff*self_active,bb*self_active])
            qb-=own;qt-=own;qm-=own
            vals={'b_n':qb[:,0],'t_n':qt[:,0],'mid_n':qm[:,0],'b_heavy_share':safe_div(qb[:,1],qb[:,0]),'t_heavy_share':safe_div(qt[:,1],qt[:,0]),'b_mean_F':safe_div(qb[:,2],qb[:,0]),'t_mean_F':safe_div(qt[:,2],qt[:,0]),'b_mean_age':safe_div(bb*qb[:,0]-qb[:,3],qb[:,0]),'t_mean_age':safe_div(tt*qt[:,0]-qt[:,3],qt[:,0])}
            ahead=earlier_push_later_takeoff(tt,bb)
            vals['remaining_before_me']=ahead
            vals['cleared_ahead']=qb[:,0]-ahead
            sortedb=np.sort(bb)
            vals['arrived_during']=np.searchsorted(sortedb,tt,side='left')-np.searchsorted(sortedb,bb,side='right')
            vals['net_growth']=qt[:,0]-qb[:,0]
            vals['winter_b_n']=qb[:,0]*d.winter.to_numpy()[idx]
            for f,x in vals.items():out[f'{prefix}_{f}'][idx]=x
        log(f'queue {prefix} complete')
    save(d,out,name)

def airline_queue(d,a):
    queue(d,a,name='airline_queue',group_specs=[('qop',['apt','op']),('qoparea',['apt','op','area'])])

def state_at(source, targets, groups, event_col, metric, query_col, windows,prefix,out):
    """Strictly preceding events; source rows at or after query are excluded."""
    n=len(targets)
    both=pd.concat([source[groups],targets[groups]],ignore_index=True)
    key=codes(*[both[g] for g in groups]);sk=key[:len(source)];tk=key[len(source):]
    st=source[event_col].to_numpy(float);sv=np.asarray(metric,float);qt=targets[query_col].to_numpy(float)
    valid=np.isfinite(st)&np.isfinite(sv)
    sg=pd.Series(np.flatnonzero(valid)).groupby(sk[valid],sort=False).apply(np.asarray).to_dict()
    for w in windows:
        for stat in ['n','mean','sd','late_share']:out[f'{prefix}_{w}h_{stat}']=np.full(n,np.nan,dtype='float32')
    for k,idx in pd.Series(np.arange(n)).groupby(tk,sort=False):
        ix=idx.to_numpy();si=sg.get(k)
        if si is None:continue
        order=np.argsort(st[si],kind='stable');times=st[si][order];v=sv[si][order]
        cs=np.r_[0,np.cumsum(v)];css=np.r_[0,np.cumsum(v*v)];cl=np.r_[0,np.cumsum(v>900)]
        hi=np.searchsorted(times,qt[ix],side='left')
        for w in windows:
            lo=np.searchsorted(times,qt[ix]-w*3600,side='left');nn=hi-lo
            mean=safe_div(cs[hi]-cs[lo],nn);sd=np.sqrt(np.maximum(0,safe_div(css[hi]-css[lo],nn)-mean**2))
            for stat,vv in [('n',nn),('mean',mean),('sd',sd),('late_share',safe_div(cl[hi]-cl[lo],nn))]:out[f'{prefix}_{w}h_{stat}'][ix]=vv

def ops(d,a):
    log('Building operational state')
    out={};dd=np.clip(d.t-d.s,-7200,21600);ad=np.clip(a.ib-a.s,-7200,21600)
    for label,groups in [('op',['apt','op']),('airport',['apt']),('area_proxy',['apt','area'])]:
        for at,q in [('t','t'),('b','b')]:
            if label=='area_proxy' and at=='b':continue
            state_at(d,d,groups,'t',dd,q,[1,3],f'ops_{label}_dep_{at}',out)
            state_at(a,d,groups,'ib',ad,q,[1,3],f'ops_{label}_arr_{at}',out)
    for phase in ['dep','arr']:
        for at in ['t','b']:
            for w in [1,3]:out[f'ops_op_minus_airport_{phase}_{at}_{w}h']=out[f'ops_op_{phase}_{at}_{w}h_mean']-out[f'ops_airport_{phase}_{at}_{w}h_mean']
    save(d,out,'ops')

def banks(d,a=None):
    log('Building schedule bank/wave features')
    out={};n=len(d);s=d.s.to_numpy();t=d.t.to_numpy();h=d.heavy.to_numpy()
    for prefix,groups in [('bank_op',['apt','op']),('bank_airport',['apt']),('bank_oprw',['apt','op','rw'])]:
        for w in [15,30,60]:
            for stat in ['count','heavy_share','before','after','late_mean']:out[f'{prefix}_{w}m_{stat}']=np.full(n,np.nan,dtype='float32')
        for stat in ['prev_gap','next_gap','phase15']:out[f'{prefix}_{stat}']=np.full(n,np.nan,dtype='float32')
        for idx in d.groupby(groups,observed=True,sort=False).indices.values():
            order=idx[np.argsort(s[idx],kind='stable')];ss=s[order];hh=h[order];delay=np.clip(t[order]-ss,-7200,21600)
            ch=np.r_[0,np.cumsum(hh)];cd=np.r_[0,np.cumsum(delay)]
            for w in [15,30,60]:
                lo=np.searchsorted(ss,ss-w*60,side='left');hi=np.searchsorted(ss,ss+w*60,side='right');nn=hi-lo-1
                bef=np.searchsorted(ss,ss,side='left')-lo;aft=hi-np.searchsorted(ss,ss,side='right')
                for stat,x in [('count',nn),('heavy_share',safe_div(ch[hi]-ch[lo]-hh,nn)),('before',bef),('after',aft),('late_mean',safe_div(cd[hi]-cd[lo]-delay,nn))]:out[f'{prefix}_{w}m_{stat}'][order]=x
            prev=np.r_[np.nan,np.diff(ss)];nxt=np.r_[np.diff(ss),np.nan]
            out[f'{prefix}_prev_gap'][order]=prev;out[f'{prefix}_next_gap'][order]=nxt
            out[f'{prefix}_phase15'][order]=safe_div(out[f'{prefix}_15m_before'][order],out[f'{prefix}_15m_count'][order])
    for w in [15,30,60]:
        out[f'bank_op_share_{w}m']=safe_div(out[f'bank_op_{w}m_count'],out[f'bank_airport_{w}m_count'])
    out['bank_winter_op15']=out['bank_op_15m_count']*d.winter.to_numpy()
    save(d,out,'banks')

def nmstate(d,a):
    log('Building recent NM timing state')
    out={}
    for field,short in [('AOBT_3_f','aobt'),('EOBT_1_f','eobt'),('IOBT_f','iobt'),('LOBT_f','lobt')]:
        gap=np.clip(d.t.to_numpy()-sec(d[field]),-3600,7200)
        for label,groups in [('apt',['apt']),('op',['apt','op']),('rw',['apt','rw'])]:
            state_at(d,d,groups,'t',gap,'t',[1,3],f'nm_{short}_{label}',out)
        own=d.t.to_numpy()-sec(d[field])
        for label in ['apt','op','rw']:
            out[f'nm_{short}_{label}_own_minus_recent']=own-out[f'nm_{short}_{label}_1h_mean']
    save(d,out,'nmstate')

def rotation(d,a):
    log('Building tail rotation')
    z=pd.read_parquet(ADSB,columns=['MVT_ID','hex','reg','prev_landing','prev_inblock'])
    z=d[['MVT_ID']].merge(z,on='MVT_ID',validate='one_to_one',sort=False)
    hx=catstr(z.hex).str.lower();rg=catstr(z.reg).str.upper().str.replace('-','',regex=False)
    tail=hx.where(hx.ne('__na__'), 'reg:'+rg)
    valid=tail.ne('reg:__NA__')
    # Ensure unknown tails never connect otherwise unrelated flights.
    tail=tail.where(valid,'missing:'+d.MVT_ID.astype(str))
    work=pd.DataFrame({'tail':tail,'t':d.t,'s':d.s,'apt':d.apt,'day':np.floor(d.t/86400),'row':np.arange(len(d))})
    work=work.sort_values(['tail','t'],kind='stable')
    g=work.groupby('tail',sort=False,observed=True)
    out={'tail_known':valid.to_numpy(float)}
    def restore(v):
        vv=np.full(len(d),np.nan,dtype='float32');vv[work.row.to_numpy()]=np.asarray(v);return vv
    prevt=g.t.shift();prevs=g.s.shift();preva=g.apt.shift()
    age=work.t-prevt;within=age.between(0,86400)
    out['tail_previous_takeoff_age']=restore(age.where(within))
    out['tail_previous_takeoff_delay']=restore((prevt-prevs).clip(-7200,21600).where(within))
    out['tail_previous_same_airport']=restore((work.apt==preva).astype(float).where(within))
    out['tail_observed_departures_today']=restore(work.groupby(['tail','day'],sort=False).cumcount()).astype('float32')
    ga=work.groupby(['tail','apt'],sort=False,observed=True);pt=ga.t.shift();ps=ga.s.shift();agea=work.t-pt
    out['tail_previous_local_takeoff_age']=restore(agea.where(agea.between(0,86400)))
    out['tail_previous_local_takeoff_delay']=restore((pt-ps).clip(-7200,21600).where(agea.between(0,86400)))
    # Match the trace-derived previous landing to official arrival movements.
    # Type-constrained nearest timestamp, <=120 s; reject nearly tied matches.
    for col in ['matched','landing_error','inblock_delay','landing_delay','taxi_in','sched_turn','same_stand','same_op','inblock_trace_error']:
        out['tail_arr_'+col]=np.full(len(d),np.nan,dtype='float32')
    keys=pd.concat([a[['apt','type']],d[['apt','type']]],ignore_index=True)
    kk=codes(keys.apt,keys.type);ak=kk[:len(a)];dk=kk[len(a):]
    arrgroups=pd.Series(np.arange(len(a))).groupby(ak,sort=False).apply(np.asarray).to_dict()
    pl=z.prev_landing.to_numpy();pi=z.prev_inblock.to_numpy()
    # Cache string-array conversion once, rather than once per type/airport.
    dv={c:d[c].to_numpy() for c in ['t','s','stand','op']}
    av={c:a[c].to_numpy() for c in ['t','s','ib','stand','op']}
    for k,indices in pd.Series(np.arange(len(d))).groupby(dk,sort=False):
        ix=indices.to_numpy();ai=arrgroups.get(k)
        if ai is None:continue
        ai=ai[np.argsort(av['t'][ai],kind='stable')];at=av['t'][ai];p=np.searchsorted(at,pl[ix]);p0=np.clip(p-1,0,len(ai)-1);p1=np.clip(p,0,len(ai)-1)
        e0=np.abs(at[p0]-pl[ix]);e1=np.abs(at[p1]-pl[ix]);choose=np.where(e0<=e1,p0,p1);err=np.minimum(e0,e1)
        other=np.maximum(e0,e1)
        good=np.isfinite(pl[ix])&(err<=120)&((other-err>=15)|(p0==p1))
        jj=ix[good];aa=ai[choose[good]]
        good2=av['ib'][aa]<=dv['t'][jj]
        jj=jj[good2];aa=aa[good2]
        out['tail_arr_matched'][ix]=0;out['tail_arr_matched'][jj]=1
        vals={'landing_error':av['t'][aa]-pl[jj],'inblock_delay':av['ib'][aa]-av['s'][aa],'landing_delay':av['t'][aa]-av['s'][aa],'taxi_in':av['ib'][aa]-av['t'][aa],'sched_turn':dv['s'][jj]-av['s'][aa],'same_stand':(dv['stand'][jj]==av['stand'][aa]).astype(float),'same_op':(dv['op'][jj]==av['op'][aa]).astype(float),'inblock_trace_error':av['ib'][aa]-pi[jj]}
        for key,v in vals.items():out['tail_arr_'+key][jj]=v
    out['tail_previous_takeoff_delay_recovered']=out['tail_previous_takeoff_delay']-(d.t.to_numpy()-d.s.to_numpy())
    save(d,out,'rotation')

def trace_inputs(d):
    z=pd.read_parquet(ADSB,columns=['MVT_ID','taxi_left_st','unc_st','n_pts'])
    z=d[['MVT_ID']].merge(z,on='MVT_ID',validate='one_to_one',sort=False)
    duration=z.taxi_left_st.to_numpy(float)
    valid=np.isfinite(duration)&(duration>=30)&(duration<=7200)&(z.unc_st.to_numpy()<=60)&(z.n_pts.to_numpy()>=5)
    return duration,valid

def trace_state(d,a):
    """Recent external ADS-B proxy disagreement with F, never actual labels."""
    log('Building neighbor ADS-B proxy state')
    duration,valid=trace_inputs(d);error=np.where(valid,np.clip(duration-d.F.to_numpy(),-1800,1800),np.nan)
    out={}
    for label,groups in [('apt',['apt']),('op',['apt','op']),('rw',['apt','rw'])]:
        for at,q in [('t','t'),('b','b')]:
            state_at(d,d,groups,'t',error,q,[.25,1,3],f'trace_proxy_error_{label}_{at}',out)
    Path('trace_coverage.json').write_text(json.dumps({'high_confidence_share':float(valid.mean()),'rule':'30<=taxi_left_st<=7200; unc_st<=60; n_pts>=5','provenance':'external ADS-B proxy, not departure label'},indent=2))
    save(d,out,'trace_state')

def trace_queue(d,a):
    log('Building queue with high-confidence neighbor trace pushbacks')
    duration,valid=trace_inputs(d);n=len(d);t=d.t.to_numpy();q_b=d.b.to_numpy();h=d.heavy.to_numpy();F=d.F.to_numpy()
    proxy=np.where(valid,duration,F);b=t-proxy;out={}
    base=pd.read_parquet('candidate_queue.parquet')
    fields=['b_n','t_n','b_mean_age','t_mean_age','b_heavy_share','t_heavy_share','remaining_before_me','b_trace_share','t_trace_share','b_mean_proxy_error','t_mean_proxy_error','b_n_minus_Fqueue','t_n_minus_Fqueue']
    for prefix,group in [('qapt',['apt']),('qrw',['apt','rw']),('qarea',['apt','area'])]:
        for key in fields:out[f'trace_{prefix}_{key}']=np.full(n,np.nan,dtype='float32')
        for idx in d.groupby(group,sort=False,observed=True).indices.values():
            tt,bb,qbb,hh,pp=t[idx],b[idx],q_b[idx],h[idx],proxy[idx]
            vv=valid[idx].astype(float);ee=np.where(valid[idx],np.clip(duration[idx]-F[idx],-1800,1800),0)
            weights=np.column_stack([np.ones(len(idx)),hh,bb,vv,ee])
            vals={}
            for at,q in [('b',qbb),('t',tt-1e-4)]:
                active=prefix_query(bb,weights,q)-prefix_query(tt,weights,q)
                own_active=((bb<=q)&(tt>q)).astype(float)
                active-=weights*own_active[:,None]
                nn=active[:,0]
                ageq=qbb if at=='b' else tt
                vals[f'{at}_n']=nn
                vals[f'{at}_mean_age']=safe_div(ageq*nn-active[:,2],nn)
                vals[f'{at}_heavy_share']=safe_div(active[:,1],nn)
                vals[f'{at}_trace_share']=safe_div(active[:,3],nn)
                vals[f'{at}_mean_proxy_error']=safe_div(active[:,4],active[:,3])
                vals[f'{at}_n_minus_Fqueue']=nn-base[f'{prefix}_{at}_n'].to_numpy()[idx]
            vals['remaining_before_me']=earlier_push_later_takeoff(tt,bb,qbb)
            for key,x in vals.items():out[f'trace_{prefix}_{key}'][idx]=x
    save(d,out,'trace_queue')

def service_history(d,a):
    log('Building recurring-flight operational history')
    source=d.copy(deep=False);source['flight_key']=catstr(d.FLIGHT)
    out={}
    metrics={'delay':np.clip(d.t-d.s,-7200,21600),'nm_gap':np.clip(d.t.to_numpy()-sec(d.AOBT_3_f),-3600,7200)}
    for label,metric in metrics.items():
        state_at(source,source,['apt','flight_key'],'t',metric,'b',[24,72,168,672],f'flight_history_{label}',out)
    save(d,out,'service_history')

def physical_runway(s):
    text=catstr(s);digits=pd.to_numeric(text.str.extract(r'^(\d{1,2})',expand=False),errors='coerce')
    suffix=text.str.extract(r'^\d{1,2}([LRC]?)',expand=False).fillna('')
    reverse=digits>18
    suffix=suffix.where(~reverse,suffix.map({'L':'R','R':'L','C':'C','':''}).fillna(''))
    number=((digits-1)%18+1).astype('Int64').astype('string')
    return (number+suffix).fillna(text)

def runway_sequence(d,a):
    log('Building runway movement sequence/wake features')
    n=len(d);out={}
    ds=pd.DataFrame({'apt':d.apt,'rw_phys':physical_runway(d.RUNWAY),'t':d.t,'arr':np.zeros(n),'heavy':d.heavy,'row':np.arange(n)})
    ass=pd.DataFrame({'apt':a.apt,'rw_phys':physical_runway(a.RUNWAY),'t':a.t,'arr':np.ones(len(a)),'heavy':a.heavy,'row':np.full(len(a),-1)})
    events=pd.concat([ds,ass],ignore_index=True)
    specs=['prev_arrival_streak','prev_departure_streak','previous_heavy_gap','phase_changes_last10','gap_after_arrival_mean10','gap_after_heavy_mean10','arrivals_during_pred_taxi','heavies_during_pred_taxi']
    specs += [f'prev{k}_{kind}' for k in [1,2,3,4] for kind in ['arrival','heavy']]
    for prefix,groups in [('seqapt',['apt']),('seqrw',['apt','rw_phys'])]:
        for key in specs:out[f'{prefix}_{key}']=np.full(n,np.nan,dtype='float32')
        for ix in events.groupby(groups,sort=False,observed=True).indices.values():
            order=ix[np.argsort(events.t.to_numpy()[ix],kind='stable')]
            tt=events.t.to_numpy()[order];phase=events.arr.to_numpy()[order];hh=events.heavy.to_numpy()[order];rows=events.row.to_numpy()[order]
            target=rows>=0;target_rows=rows[target];positions=np.flatnonzero(target)
            # Strictly earlier timestamps, handling simultaneous observations.
            p=np.searchsorted(tt,tt[target],side='left')
            vals={}
            for k in [1,2,3,4]:
                prev=np.maximum(p-k,0);ok=p>=k
                vals[f'prev{k}_arrival']=np.where(ok,phase[prev],np.nan)
                vals[f'prev{k}_heavy']=np.where(ok,hh[prev],np.nan)
            arun=np.zeros(len(tt),dtype='int32');drun=arun.copy()
            # Vectorized current streak lengths based on most recent opposite phase.
            pos=np.arange(len(tt));last_dep=np.maximum.accumulate(np.where(phase==0,pos,-1));last_arr=np.maximum.accumulate(np.where(phase==1,pos,-1))
            arun=np.where(phase==1,pos-last_dep,0);drun=np.where(phase==0,pos-last_arr,0)
            previous=np.maximum(p-1,0)
            vals['prev_arrival_streak']=np.where(p>0,arun[previous],np.nan)
            vals['prev_departure_streak']=np.where(p>0,drun[previous],np.nan)
            heavy_times=tt[hh>0];hp=np.searchsorted(heavy_times,tt[target],side='left')
            if len(heavy_times):vals['previous_heavy_gap']=np.where(hp>0,tt[target]-heavy_times[np.maximum(hp-1,0)],np.nan)
            else:vals['previous_heavy_gap']=np.full(len(p),np.nan)
            changed=np.r_[0,(phase[1:]!=phase[:-1]).astype(float)];cs=np.r_[0,np.cumsum(changed)];lo=np.maximum(1,p-9)
            vals['phase_changes_last10']=cs[p]-cs[lo]
            gaps=np.r_[np.nan,np.diff(tt)]
            for label,prior in [('arrival',phase),('heavy',hh)]:
                valid=np.r_[False,prior[:-1]>0]&np.isfinite(gaps)
                sg=np.r_[0,np.cumsum(np.where(valid,gaps,0))];cn=np.r_[0,np.cumsum(valid)]
                vals[f'gap_after_{label}_mean10']=safe_div(sg[p]-sg[lo],cn[p]-cn[lo])
            qb=d.b.to_numpy()[target_rows]
            ca=np.r_[0,np.cumsum(phase)];ch=np.r_[0,np.cumsum(hh)]
            start=np.searchsorted(tt,qb,side='left')
            vals['arrivals_during_pred_taxi']=ca[p]-ca[start]
            vals['heavies_during_pred_taxi']=ch[p]-ch[start]
            for key,x in vals.items():out[f'{prefix}_{key}'][target_rows]=x
        log(f'{prefix} complete')
    save(d,out,'runway_sequence')

def arrival_ground(d,a):
    """Inbound aircraft occupying the ground during target estimated taxi."""
    log('Building concurrent arrival-ground footprint')
    n=len(d);out={};a=a.copy(deep=False)
    a['rw_phys']=physical_runway(a.RUNWAY);d=d.copy(deep=False);d['rw_phys']=physical_runway(d.RUNWAY)
    q=d[['b','t']].to_numpy();at=a.t.to_numpy();ib=a.ib.to_numpy();h=a.heavy.to_numpy();taxi=ib-at
    valid=np.isfinite(at)&np.isfinite(ib)&(ib>at)&(taxi<=14400)
    for prefix,groups in [('in_apt',['apt']),('in_rw',['apt','rw_phys']),('in_area',['apt','area']),('in_stand',['apt','stand'])]:
        fields=[f'{atname}_{metric}' for atname in ['b','t'] for metric in ['n','heavy_share','mean_age','mean_remaining','mean_taxi']]
        for key in fields:out[f'{prefix}_{key}']=np.full(n,np.nan,dtype='float32')
        both=pd.concat([a[groups],d[groups]],ignore_index=True);k=codes(*[both[c] for c in groups]);ak=k[:len(a)];dk=k[len(a):]
        sg=pd.Series(np.flatnonzero(valid)).groupby(ak[valid],sort=False).apply(np.asarray).to_dict()
        for key,ii in pd.Series(np.arange(n)).groupby(dk,sort=False):
            idx=ii.to_numpy();ai=sg.get(key)
            if ai is None:
                for atname in ['b','t']:out[f'{prefix}_{atname}_n'][idx]=0
                continue
            weights=np.column_stack([np.ones(len(ai)),h[ai],at[ai],ib[ai],taxi[ai]])
            for j,atname in enumerate(['b','t']):
                qq=q[idx,j];active=prefix_query(at[ai],weights,qq)-prefix_query(ib[ai],weights,qq);nn=active[:,0]
                values={'n':nn,'heavy_share':safe_div(active[:,1],nn),'mean_age':safe_div(qq*nn-active[:,2],nn),'mean_remaining':safe_div(active[:,3]-qq*nn,nn),'mean_taxi':safe_div(active[:,4],nn)}
                for metric,x in values.items():out[f'{prefix}_{atname}_{metric}'][idx]=x
    base=pd.read_parquet('candidate_queue.parquet',columns=['qapt_b_n','qapt_t_n','qarea_b_n','qarea_t_n'])
    for group in ['apt','area']:
        for atname in ['b','t']:
            out[f'in_{group}_{atname}_minus_outgoing']=out[f'in_{group}_{atname}_n']-base[f'q{group}_{atname}_n'].to_numpy()
    save(d,out,'arrival_ground')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--families',nargs='+',default=['queue','rotation','ops','banks','nmstate','trace_state','trace_queue','airline_queue','service_history','runway_sequence']);args=ap.parse_args()
    d,a=load();log(f'loaded {len(d)} departures and {len(a)} arrivals')
    for name in args.families:
        globals()[name](d,a);gc.collect()

if __name__=='__main__':main()

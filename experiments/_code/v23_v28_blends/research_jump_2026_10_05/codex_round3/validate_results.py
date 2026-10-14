#!/usr/bin/env python3
"""Independent brute-force feature and metric checks; outputs validation.json."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import json, gc, resource, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2);pa.set_io_thread_count(2)
from build_features import ALL,VAL,RANK,ADSB,sec,catstr,physical_runway

checks=[]
def check(label,actual,expected,atol=.002):
    ok=bool(np.allclose(actual,expected,equal_nan=True,atol=atol,rtol=1e-5))
    checks.append({'check':label,'passed':ok,'actual':float(actual) if np.isscalar(actual) else 'array','expected':float(expected) if np.isscalar(expected) else 'array'})
    if not ok:raise AssertionError((label,actual,expected))

def main():
    m=pd.read_parquet(ALL,columns=['MVT_ID','PHASE','ADEP','ADES','MVT_TIME_UTC','SCHED_TIME_UTC','RUNWAY','STAND','WK_TBL_CAT_f','AIRCRAFT_OPERATOR_f','FLIGHT','AOBT_3_f','LOBT_f'])
    d=m[m.PHASE=='DEP'].copy().reset_index(drop=True);a=m[m.PHASE=='ARR'].copy().reset_index(drop=True);del m
    p=pd.concat([pd.read_parquet(VAL,columns=['MVT_ID','final']).rename(columns={'final':'F'}),pd.read_parquet(RANK).rename(columns={'pred':'F'})])
    d=d.merge(p,on='MVT_ID',validate='one_to_one',sort=False)
    for df,col in [(d,'ADEP'),(a,'ADES')]:
        df['apt']=catstr(df[col]);df['t']=sec(df.MVT_TIME_UTC);df['s']=sec(df.SCHED_TIME_UTC);df['op']=catstr(df.AIRCRAFT_OPERATOR_f)
        missing=df.op.eq('__NA__');df.loc[missing,'op']='flight:'+catstr(df.loc[missing,'FLIGHT']).str.extract(r'^([A-Z]+)',expand=False).fillna('__unknown__')
    d['b']=d.t-d.F;d['rw']=catstr(d.RUNWAY);d['area']=catstr(d.STAND).str[:2];d['heavy']=d.WK_TBL_CAT_f.isin(['H','J'])
    rng=np.random.default_rng(8741)
    # Two rows per airport in each year, deterministic and includes rank.
    samples=[]
    year=d.MVT_TIME_UTC.dt.year
    for apt in sorted(d.apt.unique()):
        for yr in [2025,2026]:samples.extend(rng.choice(np.flatnonzero((d.apt==apt)&(year==yr)),2,replace=False))
    idx=pd.read_parquet('departure_index.parquet')
    files=sorted(Path('.').glob('candidate_*.parquet'))
    for file in files:
        ids=pd.read_parquet(file,columns=['MVT_ID']).MVT_ID.to_numpy()
        check(file.name+' IDs/order',ids,idx.MVT_ID.to_numpy(),atol=0)
    f=pd.read_parquet('candidate_queue.parquet').iloc[samples].reset_index(drop=True)
    tv,bv,hv,Fv=[d[x].to_numpy() for x in ['t','b','heavy','F']]
    aptv,rwv,av=[d[x].to_numpy() for x in ['apt','rw','area']]
    for j,i in enumerate(samples):
        for pre,mask in [('qapt',aptv==aptv[i]),('qrw',(aptv==aptv[i])&(rwv==rwv[i])),('qarea',(aptv==aptv[i])&(av==av[i]))]:
            mask[i]=False
            for at,q in [('b',bv[i]),('t',tv[i]-1e-4),('mid',(bv[i]+tv[i])/2)]:
                active=mask&(bv<=q)&(tv>q)
                check(f'queue row={i} {pre}_{at}_n',f.loc[j,f'{pre}_{at}_n'],active.sum(),atol=0)
                if at!='mid':
                    check(f'queue row={i} {pre}_{at}_heavy_share',f.loc[j,f'{pre}_{at}_heavy_share'],hv[active].mean() if active.any() else np.nan)
                    check(f'queue row={i} {pre}_{at}_mean_F',f.loc[j,f'{pre}_{at}_mean_F'],Fv[active].mean() if active.any() else np.nan)
                    qage=bv[i] if at=='b' else tv[i]
                    check(f'queue row={i} {pre}_{at}_mean_age',f.loc[j,f'{pre}_{at}_mean_age'],(qage-bv[active]).mean() if active.any() else np.nan,atol=.15)
            ahead=mask&(bv<bv[i])&(tv>tv[i])
            check(f'queue row={i} {pre}_remaining_before_me',f.loc[j,f'{pre}_remaining_before_me'],ahead.sum(),atol=0)
    del f;gc.collect()
    if Path('candidate_nmstate.parquet').exists():
        f=pd.read_parquet('candidate_nmstate.parquet').iloc[samples].reset_index(drop=True)
        gap=np.clip(tv-sec(d.AOBT_3_f),-3600,7200)
        for j,i in enumerate(samples):
            mask=(aptv==aptv[i])&(tv<tv[i])&(tv>=tv[i]-3600)&np.isfinite(gap)
            check(f'nmstate row={i} apt mean',f.loc[j,'nm_aobt_apt_1h_mean'],gap[mask].mean() if mask.any() else np.nan)
            check(f'nmstate row={i} apt count',f.loc[j,'nm_aobt_apt_1h_n'],mask.sum(),atol=0)
        del f
    if Path('candidate_ops.parquet').exists():
        f=pd.read_parquet('candidate_ops.parquet').iloc[samples].reset_index(drop=True);delay=np.clip(tv-d.s.to_numpy(),-7200,21600);opv=d.op.to_numpy()
        for j,i in enumerate(samples):
            mask=(aptv==aptv[i])&(opv==opv[i])&(tv<bv[i])&(tv>=bv[i]-10800)
            check(f'ops row={i} op dep b mean',f.loc[j,'ops_op_dep_b_3h_mean'],delay[mask].mean() if mask.any() else np.nan)
        del f
    if Path('candidate_banks.parquet').exists():
        f=pd.read_parquet('candidate_banks.parquet').iloc[samples].reset_index(drop=True);sv=d.s.to_numpy();opv=d.op.to_numpy()
        for j,i in enumerate(samples):
            mask=(aptv==aptv[i])&(opv==opv[i])&(np.abs(sv-sv[i])<=900);mask[i]=False
            check(f'banks row={i} op15 count',f.loc[j,'bank_op_15m_count'],mask.sum(),atol=0)
            check(f'banks row={i} op15 heavy share',f.loc[j,'bank_op_15m_heavy_share'],hv[mask].mean() if mask.any() else np.nan)
        del f
    if Path('candidate_trace_queue.parquet').exists():
        z=d[['MVT_ID']].merge(pd.read_parquet(ADSB,columns=['MVT_ID','taxi_left_st','unc_st','n_pts']),on='MVT_ID',validate='one_to_one',sort=False)
        durations=z.taxi_left_st.to_numpy();known=np.isfinite(durations)&(durations>=30)&(durations<=7200)&(z.unc_st.to_numpy()<=60)&(z.n_pts.to_numpy()>=5)
        proxy=np.where(known,durations,Fv);proxy_b=tv-proxy
        f=pd.read_parquet('candidate_trace_queue.parquet').iloc[samples].reset_index(drop=True)
        st=pd.read_parquet('candidate_trace_state.parquet').iloc[samples].reset_index(drop=True)
        for j,i in enumerate(samples):
            mask=aptv==aptv[i];mask[i]=False
            for at,q in [('b',bv[i]),('t',tv[i]-1e-4)]:
                active=mask&(proxy_b<=q)&(tv>q)
                check(f'trace queue row={i} {at} count',f.loc[j,f'trace_qapt_{at}_n'],active.sum(),atol=0)
                check(f'trace queue row={i} {at} trace share',f.loc[j,f'trace_qapt_{at}_trace_share'],known[active].mean() if active.any() else np.nan)
            past=(aptv==aptv[i])&(tv<tv[i])&(tv>=tv[i]-3600)&known
            error=np.clip(durations[past]-Fv[past],-1800,1800)
            check(f'trace state row={i} mean',st.loc[j,'trace_proxy_error_apt_t_1h_mean'],error.mean() if len(error) else np.nan)
        del f,st,z
    if Path('candidate_airline_queue.parquet').exists():
        f=pd.read_parquet('candidate_airline_queue.parquet').iloc[samples].reset_index(drop=True);opv=d.op.to_numpy()
        for j,i in enumerate(samples):
            active=(aptv==aptv[i])&(opv==opv[i])&(bv<=bv[i])&(tv>bv[i]);active[i]=False
            check(f'airline queue row={i} b count',f.loc[j,'qop_b_n'],active.sum(),atol=0)
        del f
    if Path('candidate_service_history.parquet').exists():
        f=pd.read_parquet('candidate_service_history.parquet').iloc[samples].reset_index(drop=True);fv=catstr(d.FLIGHT).to_numpy();delay=np.clip(tv-d.s.to_numpy(),-7200,21600)
        for j,i in enumerate(samples):
            past=(aptv==aptv[i])&(fv==fv[i])&(tv<bv[i])&(tv>=bv[i]-28*86400)
            check(f'service history row={i} 28-day mean',f.loc[j,'flight_history_delay_672h_mean'],delay[past].mean() if past.any() else np.nan)
        del f
    if Path('candidate_runway_sequence.parquet').exists():
        check('opposite physical runway ends',physical_runway(pd.Series(['09L','27R','09R','27L','18','36'])).to_numpy()==np.array(['9L','9L','9R','9R','18','18']),np.ones(6,bool),atol=0)
        f=pd.read_parquet('candidate_runway_sequence.parquet').iloc[samples].reset_index(drop=True)
        arr_apt=a.apt.to_numpy();at=a.t.to_numpy();ah=a.WK_TBL_CAT_f.isin(['H','J']).to_numpy()
        for j,i in enumerate(samples):
            dp=(aptv==aptv[i])&(tv<tv[i]);ap=(arr_apt==aptv[i])&(at<tv[i])
            times=np.r_[tv[dp],at[ap]];phases=np.r_[np.zeros(dp.sum()),np.ones(ap.sum())];heavies=np.r_[hv[dp],ah[ap]];order=np.argsort(times,kind='stable')
            for k in [1,2,3,4]:
                # Equal-second event ties can have an arbitrary stable order;
                # compare only when the kth predecessor is temporally unique.
                atpos=len(times)-k
                unique=(atpos==0 or times[order[atpos]]!=times[order[atpos-1]]) and (atpos==len(times)-1 or times[order[atpos]]!=times[order[atpos+1]])
                if unique:
                    check(f'runway sequence row={i} prev{k} arrival',f.loc[j,f'seqapt_prev{k}_arrival'],phases[order[-k]],atol=0)
                    check(f'runway sequence row={i} prev{k} heavy',f.loc[j,f'seqapt_prev{k}_heavy'],heavies[order[-k]],atol=0)
            during=(arr_apt==aptv[i])&(at>=bv[i])&(at<tv[i])
            check(f'runway sequence row={i} arrivals during taxi',f.loc[j,'seqapt_arrivals_during_pred_taxi'],during.sum(),atol=0)
        del f
    if Path('candidate_arrival_ground.parquet').exists():
        blocks=pd.read_parquet(ALL,columns=['MVT_ID','BLOCK_TIME_UTC'],filters=[('PHASE','==','ARR')]).set_index('MVT_ID').reindex(a.MVT_ID.to_numpy())
        at=a.t.to_numpy();ib=sec(blocks.BLOCK_TIME_UTC);taxi=ib-at;av=a.apt.to_numpy();ast=catstr(a.STAND).to_numpy();dst=catstr(d.STAND).to_numpy();valid=(taxi>0)&(taxi<=14400);ah=a.WK_TBL_CAT_f.isin(['H','J']).to_numpy()
        f=pd.read_parquet('candidate_arrival_ground.parquet').iloc[samples].reset_index(drop=True)
        for j,i in enumerate(samples):
            for group,gm in [('apt',av==aptv[i]),('stand',(av==aptv[i])&(ast==dst[i]))]:
                for atname,q in [('b',bv[i]),('t',tv[i])]:
                    active=valid&gm&(at<=q)&(ib>q)
                    check(f'arrival ground row={i} {group} {atname} count',f.loc[j,f'in_{group}_{atname}_n'],active.sum(),atol=0)
                    for metric,values in [('heavy_share',ah),('mean_age',q-at),('mean_remaining',ib-q),('mean_taxi',taxi)]:
                        check(f'arrival ground row={i} {group} {atname} {metric}',f.loc[j,f'in_{group}_{atname}_{metric}'],values[active].mean() if active.any() else np.nan,atol=.15)
        del f,blocks
    rotation={}
    if Path('candidate_rotation.parquet').exists():
        f=pd.read_parquet('candidate_rotation.parquet')
        rotation={'tail_known_share':float(f.tail_known.mean()),'arrival_match_share':float(f.tail_arr_matched.mean()),'matched_same_operator_share':float(f.tail_arr_same_op.mean()),'matched_same_stand_share':float(f.tail_arr_same_stand.mean()),'previous_takeoff_share':float(f.tail_previous_takeoff_delay.notna().mean())}
        check('unknown tail history cannot connect',int(f.loc[f.tail_known==0,'tail_previous_takeoff_delay'].notna().sum()),0,atol=0)
        check('previous takeoff strictly earlier',bool((f.tail_previous_takeoff_age.dropna()>=0).all()),True,atol=0)
        del f
    val=pd.read_parquet(VAL);scores=pd.read_csv('scores.csv')
    for row in scores[scores.group=='overall'].itertuples():
        corr=0 if row.family=='F' else np.load(f'oof_correction_{row.family}.npy')
        pred=val.final.to_numpy()+row.shrink*corr
        mask=np.ones(len(val),bool) if row.scope=='all' else val.y.to_numpy()<=7200
        mse=np.mean((val.y.to_numpy()[mask]-pred[mask])**2)
        check(f'score arithmetic {row.family} {row.shrink} {row.scope}',row.mse,mse,atol=1e-8)
        for group in ['airport','fold','airport_fold']:
            sub=scores[(scores.family==row.family)&(scores.shrink==row.shrink)&(scores.scope==row.scope)&(scores.group==group)]
            check(f'weighted aggregation {row.family} {row.shrink} {row.scope} {group}',row.mse,np.average(sub.mse,weights=sub.n),atol=1e-8)
            check(f'population totals {row.family} {row.shrink} {row.scope} {group}',row.n,sub.n.sum(),atol=0)
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1e9 if sys.platform=='darwin' else 1e6)
    assert peak<10
    output={'status':'passed','checks_passed':len(checks),'sample_rows':len(samples),'sample_years':[2025,2026],'airports':10,'peak_process_RSS_GB':peak,'rotation_coverage':rotation,'checks':checks}
    Path('validation.json').write_text(json.dumps(output,indent=2))
    print(json.dumps({k:v for k,v in output.items() if k!='checks'},indent=2),flush=True)

if __name__=='__main__':main()

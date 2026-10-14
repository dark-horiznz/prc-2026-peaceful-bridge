#!/usr/bin/env python3
"""Strict outer month-pair evaluation; no stacking of precomputed OOF features.
All new predictions use fixed exp13 n for scoring. Training n is regenerated
using only the outer training months, matching exp13's inner normal-taxi fit.
"""
from pathlib import Path
import argparse,json,time,resource,sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from build_rome_features import rolling_stats
import os
FE=os.environ['PRC_V10_WORK']+'/feats.parquet'
AL=os.environ['PRC_MOVEMENTS']
OOF=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','research_gap_2026_10_04','rome','exp13_oof.parquet')
FOLDS=[(1,7),(2,8),(3,9),(4,10),(5,11),(6,12)]
P=dict(objective='binary',learning_rate=.05,num_leaves=31,min_data_in_leaf=40,feature_fraction=.7,bagging_fraction=.8,bagging_freq=1,lambda_l2=5,verbose=-1,num_threads=4,seed=1)
RP=dict(objective='regression',learning_rate=.05,num_leaves=63,min_data_in_leaf=40,feature_fraction=.7,bagging_fraction=.8,bagging_freq=1,lambda_l2=5,verbose=-1,num_threads=4)
def sig(z):return 1/(1+np.exp(-np.clip(z,-35,35)))
def prepare():
    f=pd.read_parquet(FE,filters=[('apt','==','LIRF')]);base=[c for c in f.columns if c not in ['MVT_ID','split','period','y','apt']]
    raw=pd.read_parquet('rome_candidate_raw_features.parquet');oof=pd.read_parquet(OOF).reset_index(drop=True)
    if Path('rome_extra_raw_features.parquet').exists():
        raw=raw.merge(pd.read_parquet('rome_extra_raw_features.parquet'),on='MVT_ID',validate='one_to_one')
    if Path('rome_geo_raw_features.parquet').exists():
        raw=raw.merge(pd.read_parquet('rome_geo_raw_features.parquet'),on='MVT_ID',validate='one_to_one')
    a=pd.read_parquet(AL,columns=['MVT_ID','PHASE','ADEP','FLIGHT','AIRCRAFT_OPERATOR_f','BLOCK_TIME_UTC','SCHED_TIME_UTC'])
    a=a[(a.PHASE=='DEP')&(a.ADEP=='LIRF')].copy();a['cp']=((a.BLOCK_TIME_UTC-a.SCHED_TIME_UTC).dt.total_seconds().abs()<=6).astype(int)
    a['Fl']=a.FLIGHT.astype(str);a['Op']=a.AIRCRAFT_OPERATOR_f.astype(str)
    x=f.merge(a[['MVT_ID','cp','Fl','Op']],on='MVT_ID',validate='one_to_one').merge(raw.drop(columns=['split','month']),on='MVT_ID',validate='one_to_one')
    x['month']=x.period%100;x['nm']=x.aobt_missing.eq(0).astype(int);x['lbl']=x.split.eq('train')&x.y.notna()&(x.y<85000)
    for c in base:
        if c.startswith('c_'):x[c]=x[c].astype('category')
    for c in ['reg_country','hex_country','stand_hundred','stand_ten']:x[c]=x[c].astype('category')
    d=x[x.lbl].copy().reset_index(drop=True);q=oof.set_index('MVT_ID').reindex(d.MVT_ID)
    assert q.p_sse.notna().all() and len(d)==len(oof)
    assert np.allclose(d.y,q.y) and np.array_equal(d.cp,q.cp) and np.allclose(d.g_SCHED,q.g)
    for c in ['g','n','p_log','p_sse','fold']:d[c]=q[c].to_numpy()
    return x,d,base

def add_te(df,months,key,prefix,original=False):
    tr=df.lbl&df.month.isin(months)&df[key].notna()
    def stats(mask):
        s=df.loc[mask,[key,'cp','nm','g_SCHED']].copy();s['delayed']=(s.g_SCHED>(3600 if original else 1200)).astype(int);s['dcp']=s.delayed*s.cp
        return s.groupby(key,observed=True).agg(n=('cp','size'),cs=('cp','sum'),nm=('nm','sum'),dn=('delayed','sum'),dcs=('dcp','sum'))
    total=stats(tr);out=pd.DataFrame(index=df.index)
    for month,rows in [(None,~(df.lbl&df.month.isin(months)))]+[(m,df.lbl&df.month.eq(m)) for m in months]:
        if not rows.any():continue
        st=total if month is None else total.sub(stats(tr&df.month.eq(month)),fill_value=0)
        vals={c:df.loc[rows,key].map(st[c]).fillna(0).to_numpy() for c in st}
        n=vals['n'];dn=vals['dn'];smooth=3 if original else 10;prior=.15 if original else .18
        out.loc[rows,prefix+'_n']=n;out.loc[rows,prefix+'_cprate']=(vals['cs']+prior*smooth)/(n+smooth)
        out.loc[rows,prefix+'_nmrate']=(vals['nm']+(.9 if original else .99)*smooth)/(n+smooth)
        out.loc[rows,prefix+'_delayed']=(dn+.3*smooth)/(n+smooth)
        if not original:out.loc[rows,prefix+'_delay_cprate']=(vals['dcs']+.18*smooth)/(dn+smooth)
    if original:
        return out[[prefix+'_nmrate',prefix+'_cprate',prefix+'_n',prefix+'_delayed']].astype('float64')
    return out.astype('float32')

def handler_features(df,months):
    """Learn airline groups from training-month ARR profiles, never DEP labels.
    Group windows exclude the queried airline (the closed own-airline signal).
    """
    arr=pd.read_parquet('rome_arrival_context.parquet');s=arr[(arr.split=='train')&arr.month.isin(months)].copy()
    st=s.groupby(['airline','month'],observed=True).arr_copy.agg(['sum','size'])
    rate=((st['sum']+.18*20)/(st['size']+20)).unstack('month').reindex(columns=months).fillna(.18)
    counts=s.airline.value_counts();keep=counts[counts>=50].index;rate=rate.reindex(keep)
    # Month-to-month pattern and physical stand distribution are source proxies.
    stand=pd.crosstab(s.airline,s.stand_hundred).reindex(keep).fillna(0);stand=stand.div(stand.sum(axis=1),axis=0)
    profile=pd.concat([rate.add_prefix('month_'),stand.add_prefix('stand_')*.5],axis=1)
    z=StandardScaler().fit_transform(profile);out=pd.DataFrame(index=df.index)
    for k in [6,12]:
        km=KMeans(n_clusters=min(k,len(z)),random_state=19,n_init=10).fit(z)
        mapping=pd.Series(km.labels_.astype(str),index=profile.index)
        q=df[['airline','take_sec']].copy();e=arr.copy();q['handler']=q.airline.map(mapping).fillna('unseen');e['handler']=e.airline.map(mapping).fillna('unseen')
        out[f'handler_{k}_group']=q.handler.astype('category')
        for w in [21600,86400]:out=pd.concat([out,rolling_stats(q,e,'handler','handler',w,f'handler_{k}_{w}',True)],axis=1)
        # Long-run arrival profile is static and available in the training year.
        out[f'handler_{k}_profile_mean']=df.airline.map(rate.mean(axis=1)).astype('float32')
    return out

def fold_data(df,months,handler=True):
    cache=Path('fold_feature_cache');cache.mkdir(exist_ok=True)
    tag='all' if len(months)==12 else 'except_'+'_'.join(map(str,sorted(set(range(1,13))-set(months))))
    path=cache/(tag+'.parquet')
    if path.exists():
        new=pd.read_parquet(path);assert np.array_equal(new.MVT_ID,df.MVT_ID)
        return pd.concat([df.reset_index(drop=True),new.drop(columns='MVT_ID').reset_index(drop=True)],axis=1),list(new.drop(columns='MVT_ID').columns)
    parts=[add_te(df,months,'Fl','f',True),add_te(df,months,'Op','o',True)]
    for key in ['tail','reg_country','hex_country']:parts.append(add_te(df,months,key,'te_'+key))
    parts.append(handler_features(df,months));new=pd.concat(parts,axis=1);new.insert(0,'MVT_ID',df.MVT_ID.to_numpy());new.to_parquet(path,index=False)
    return pd.concat([df.reset_index(drop=True),new.drop(columns='MVT_ID').reset_index(drop=True)],axis=1),list(new.drop(columns='MVT_ID').columns)

def departure_handler_features(df,months):
    """Groups learned from DEP copy variation, restricted to outer training labels.
    Arrival peer readouts remain label-free and exclude the queried airline.
    """
    arr=pd.read_parquet('rome_arrival_context.parquet');s=df[df.lbl&df.month.isin(months)].copy()
    st=s.groupby(['airline','month'],observed=True).cp.agg(['sum','size'])
    rate=((st['sum']+.18*20)/(st['size']+20)).unstack('month').reindex(columns=months).fillna(.18)
    counts=s.airline.value_counts();rate=rate.reindex(counts[counts>=50].index)
    variation=rate.sub(rate.mean(axis=1),axis=0);variation['mean']=rate.mean(axis=1)
    variation.columns=variation.columns.astype(str);z=StandardScaler().fit_transform(variation)
    out=pd.DataFrame(index=df.index)
    for k in [6,12]:
        km=KMeans(n_clusters=k,random_state=19,n_init=10).fit(z);mapping=pd.Series(km.labels_.astype(str),index=rate.index)
        q=df[['airline','take_sec']].copy();e=arr.copy();q['handler']=q.airline.map(mapping).fillna('unseen');e['handler']=e.airline.map(mapping).fillna('unseen')
        out[f'dep_handler_{k}_group']=q.handler.astype('category')
        for w in [21600,86400]:out=pd.concat([out,rolling_stats(q,e,'handler','handler',w,f'dep_handler_{k}_{w}',True)],axis=1)
    return out

def normal_train(tr,cols,months,tag):
    cache=Path('fold_feature_cache')/('n_'+tag+'.parquet')
    if cache.exists():
        q=pd.read_parquet(cache);assert np.array_equal(q.MVT_ID,tr.MVT_ID);return q.n.to_numpy()
    p=np.zeros(len(tr));mos=tr.month.to_numpy()
    for grp in [months[0::3],months[1::3],months[2::3]]:
        mask=np.isin(mos,grp);s=tr.loc[~mask&tr.cp.eq(0)]
        m=lgb.train(RP,lgb.Dataset(s[cols],s.y.clip(upper=7200)),150);p[mask]=m.predict(tr.loc[mask,cols],num_threads=4)
    pd.DataFrame({'MVT_ID':tr.MVT_ID,'n':p}).to_parquet(cache,index=False)
    return p

def add_nm_gates(df):
    """Arrival features exposed specifically when outbound AOBT/NM is missing."""
    gate=pd.DataFrame({
        'nm_gate_'+c:df[c].where(df.nm.eq(0))
        for c in df if c.startswith('fallback_stand_arr_')
    },index=df.index)
    return pd.concat([df,gate],axis=1)

def fit_pair(tr,te,cols,ntr,seed=None):
    ma=lgb.train(P if seed is None else {**P,'seed':seed},lgb.Dataset(tr[cols],tr.cp),220)
    za=ma.predict(tr[cols],raw_score=True,num_threads=4);zt=ma.predict(te[cols],raw_score=True,num_threads=4)
    g=tr.g_SCHED.to_numpy();y=tr.y.to_numpy();delta=g-ntr
    def obj(z,ds):
        p=sig(z);r=p*g+(1-p)*ntr-y
        grad=2*r*delta*p*(1-p);hess=np.maximum(2*(delta*p*(1-p))**2,1e3)
        return grad/1e4,hess/1e4
    mb=lgb.train({**P,'objective':obj,'learning_rate':.03,'min_data_in_leaf':60,'num_leaves':15,'seed':2 if seed is None else seed+1},lgb.Dataset(tr[cols],tr.cp,init_score=za),150)
    return sig(zt),sig(zt+mb.predict(te[cols],raw_score=True,num_threads=4)),ma,mb

def sets(df):
    clock=[c for c in df if c.startswith('clock_')]
    tail=[c for c in df if c.startswith('te_') or c.startswith('tail_prev') or c=='tail_day_sequence']+['reg_country','hex_country']
    linked=[c for c in df if c.startswith('tail_arr_')]+[c for c in df if c.startswith('ads_prev_')]
    stand=[c for c in df if c.startswith('stand_arr_')]
    ops=[c for c in df if c.startswith('ops_')]+['stand_hundred','stand_ten']
    handler=[c for c in df if c.startswith('handler_')]
    position=['ads_stand_lat','ads_stand_lon','ads_first_lat','ads_first_lon','ads_st_dist_min','ads_d_first_st']
    avail=['ads_has_tail','ads_n_pts','ads_partial','ads_match_cs']
    ids=[c for c in df if c.startswith('id_')];dest=[c for c in df if c.startswith('dest_arr_')]
    allnew=list(dict.fromkeys(clock+tail+linked+stand+ops+handler+position+avail))
    fallback=[c for c in df if c.startswith('fallback_')];callsign=[c for c in df if c.startswith('callsign_')];dep_handler=[c for c in df if c.startswith('dep_handler_')]
    ads_timing=['ads_dt_takeoff','ads_match_cs','ads_partial','ads_n_pts','ads_max_gap']
    geo=[c for c in df if c.startswith('geo_')]
    dates=['clock_day_diff','clock_midnight_rollover','clock_sched_previous_day','clock_before_schedule']
    sched=[c for c in clock if c.startswith('clock_sched_') and c!='clock_sched_previous_day']
    fs=[c for c in fallback if c.startswith('fallback_stand_arr_')]
    compact=['fallback_stand_arr_'+c for c in ['found','arr_copy','arr_taxi','arr_invalid','arr_nm_missing','block_to_sched','block_to_take','copy_x_negative_turn','copy_x_arr_delay']]
    gated=[c for c in df if c.startswith('nm_gate_')]
    return {'base':[],'availability':avail,'clock_rollover':clock,'tail_history':tail+avail,'tail_arrival':linked+avail,'stand_arrival_interactions':stand,'stand_neighbors':ops,'handler_peers':handler,'stand_position':position+avail,'all_new':allnew,'nm_id_order':ids,'destination_arrival':dest,'extra_combined':ids+dest,'arrival_fallbacks':fallback+avail,'callsign_shape':callsign,'dep_handler_peers':dep_handler,'ads_takeoff_timing':ads_timing,'clock_fallbacks':clock+fallback+callsign+ads_timing,'expanded_all':allnew+ids+dest+fallback+callsign+dep_handler+ads_timing,'geo_stand_consistency':geo+avail,'clock_dates':dates,'clock_schedule':sched,'fallback_geo':fallback+geo+avail,'fallback_stand_only':fs,'fallback_compact':compact,'fallback_stand_dates':fs+dates,'fallback_nm_gated':gated}

def metric(df,p,tag,fold):
    y=df.y.to_numpy();g=df.g.to_numpy();n=df.n.to_numpy();cp=df.cp.to_numpy();err=(p*g+(1-p)*n-y)**2;out=[]
    for sub,mask in [('all',np.ones(len(df),bool)),('delayed',g>1200),('tail_available',df.ads_has_tail.eq(1).to_numpy()),('tail_linked',df.tail_arr_found.eq(1).to_numpy())]:
        b=(df.p_sse.to_numpy()*g+(1-df.p_sse.to_numpy())*n-y)**2
        bl=(df.p_log.to_numpy()*g+(1-df.p_log.to_numpy())*n-y)**2
        out.append(dict(model=tag,fold=str(fold),subset=sub,rows=int(mask.sum()),auc=float(roc_auc_score(cp[mask],p[mask])) if len(np.unique(cp[mask]))>1 else np.nan,sse=float(err[mask].sum()),base_sse=float(b[mask].sum()),log_sse=float(bl[mask].sum()),rmse=float(np.sqrt(err[mask].mean()))))
    return out

def summarize(detail,preds,d):
    s=detail.groupby(['model','subset'],sort=False).agg(rows=('rows','sum'),mean_fold_auc=('auc','mean'),sse=('sse','sum'),base_sse=('base_sse','sum'),log_sse=('log_sse','sum'),fold_wins=('sse',lambda _:0))
    for (model,sub),q in detail.groupby(['model','subset']):s.loc[(model,sub),'fold_wins']=int((q.sse<q.base_sse).sum())
    s['gain_pct']=100*(1-s.sse/s.base_sse);s['gain_vs_log_pct']=100*(1-s.sse/s.log_sse);s['rmse']=np.sqrt(s.sse/s.rows)
    return s.reset_index().sort_values(['subset','gain_pct'],ascending=[True,False])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sets',default='all');ap.add_argument('--folds',default='all');ap.add_argument('--export',default='');ap.add_argument('--out-prefix',default='rome');ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    x,d,base=prepare();rows=[];preds=pd.DataFrame({'MVT_ID':d.MVT_ID});start=time.time()
    # Baselines use exactly the scoring rows of every candidate.
    for fold in FOLDS:
        te=d[d.month.isin(fold)]
        for tag in ['p_log','p_sse']:rows.extend(metric(te,te[tag].to_numpy(),tag,fold))
    if args.resume and Path(args.out_prefix+'_feature_eval.csv').exists():
        rows=pd.read_csv(args.out_prefix+'_feature_eval.csv').to_dict('records')
        preds=pd.read_parquet(args.out_prefix+'_stage2_oof_predictions.parquet')
        assert np.array_equal(preds.MVT_ID,d.MVT_ID)
    if args.export:raise RuntimeError('Use export_rome_features.py after reviewing OOF results')
    selected=None if args.sets=='all' else args.sets.split(',')
    chosen_folds=FOLDS if args.folds=='all' else [FOLDS[int(i)] for i in args.folds.split(',')]
    for fold in chosen_folds:
        months=[m for m in range(1,13) if m not in fold];dd,new=fold_data(d,months)
        if selected is None or 'fallback_nm_gated' in selected:
            dd=add_nm_gates(dd)
        if selected is None or any(c in selected for c in ['dep_handler_peers','expanded_all']):
            dd=pd.concat([dd,departure_handler_features(dd,months)],axis=1)
        tr=dd[dd.month.isin(months)].copy();te=dd[dd.month.isin(fold)].copy()
        cols0=base+[p+'_'+c for p in ['f','o'] for c in ['nmrate','cprate','n','delayed']];ntr=normal_train(tr,cols0,months,'_'.join(map(str,fold)))
        for name,extra in sets(dd).items():
            if selected is not None and name not in selected:continue
            if any(r['model']==name+'_sse' and r['fold']==str(fold) and r['subset']=='all' for r in rows):continue
            cols=list(dict.fromkeys(cols0+extra))
            pl,ps,ma,mb=fit_pair(tr,te,cols,ntr)
            for suffix,p in [('log',pl),('sse',ps)]:
                tag=name+'_'+suffix;rows.extend(metric(te,p,tag,fold))
                preds.loc[preds.MVT_ID.isin(te.MVT_ID),tag]=pd.Series(p,index=te.MVT_ID).reindex(preds.loc[preds.MVT_ID.isin(te.MVT_ID),'MVT_ID']).to_numpy()
            imp=pd.DataFrame({'feature':cols,'log_gain':ma.feature_importance('gain'),'sse_gain':mb.feature_importance('gain')});imp.to_csv('importance_'+name+'_'+str(fold[0])+'.csv',index=False)
            q=rows[-3];print(f'fold={fold} set={name} delay_gain={100*(1-q["sse"]/q["base_sse"]):.3f}% time={time.time()-start:.0f}s',flush=True)
            pd.DataFrame(rows).to_csv(args.out_prefix+'_feature_eval.csv',index=False);preds.to_parquet(args.out_prefix+'_stage2_oof_predictions.parquet',index=False)
        print('fold done',fold,flush=True)
    detail=pd.DataFrame(rows);summary=summarize(detail,preds,d);summary.to_csv(args.out_prefix+'_feature_summary.csv',index=False)
    print(summary[summary.subset.isin(['all','delayed'])].to_string(index=False),flush=True)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024)
    Path(args.out_prefix+'_evaluation_audit.json').write_text(json.dumps({'rows':len(d),'delayed_rows':int((d.g>1200).sum()),'runtime_sec':time.time()-start,'folds':chosen_folds,'sets':selected,'outer_safe':True,'fixed_exp13_n':True,'threads':4,'peak_rss_mb':rss},indent=2))
if __name__=='__main__':main()

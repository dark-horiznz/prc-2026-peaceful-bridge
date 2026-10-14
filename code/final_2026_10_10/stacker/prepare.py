"""Build label-free movement tensors and departure-prediction aggregates.

All generated files stay under this script's directory. Departure BLOCK_TIME_UTC
and TAXITIME_SEC are never used as features. Arrival block/taxi-in are allowed.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '6')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '6')
from pathlib import Path
import json, time, gc
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ['PRC_STACK_CACHE'])
SOURCE = os.environ['PRC_MOVEMENTS']
EVAL = os.environ['PRC_STACK_EVAL']
RANK = os.environ['PRC_STACK_RANK']
TIME_COLS = ['SCHED_TIME_UTC', 'LOBT_f', 'IOBT_f', 'EOBT_1_f', 'AOBT_3_f', 'ARVT_1_f', 'ARVT_3_f']
CAT_COLS = ['airport', 'RUNWAY', 'STAND', 'AIRCRAFT_TYPE', 'AIRCRAFT_OPERATOR_f', 'WK_TBL_CAT_f', 'other_airport']

def log(s):
    print(time.strftime('%H:%M:%S'), s, flush=True)

def save(name, arr):
    np.save(CACHE / (name + '.npy'), arr)

def seconds(s):
    a = s.to_numpy(dtype='datetime64[s]').astype(np.int64)
    return np.where(a < 0, np.nan, a).astype(np.float64)

def main():
    CACHE.mkdir(exist_ok=True)
    cols = ['MVT_ID', 'PHASE', 'ADEP', 'ADES', 'MVT_TIME_UTC', 'BLOCK_TIME_UTC', 'split'] + TIME_COLS + CAT_COLS[1:-1]
    d = pd.read_parquet(SOURCE, columns=list(dict.fromkeys(cols)))
    dep = d.PHASE.eq('DEP').to_numpy()
    d['airport'] = np.where(dep, d.ADEP, d.ADES)
    d['other_airport'] = np.where(dep, d.ADES, d.ADEP)
    d = d.sort_values(['airport', 'MVT_TIME_UTC', 'MVT_ID']).reset_index(drop=True)
    dep = d.PHASE.eq('DEP').to_numpy()
    t = seconds(d.MVT_TIME_UTC)
    e = pd.read_parquet(EVAL)
    rank = pd.read_parquet(RANK)
    assert not d.MVT_ID.duplicated().any() and not e.MVT_ID.duplicated().any() and not rank.MVT_ID.duplicated().any()
    # Target order: provided OOF rows followed by provided ranking rows.
    target = pd.concat([e[['MVT_ID']], rank[['MVT_ID']]], ignore_index=True)
    idx = pd.Index(d.MVT_ID).get_indexer(target.MVT_ID).astype(np.int32)
    assert (idx >= 0).all() and dep[idx].all() and len(idx) == dep.sum()
    assert np.array_equal(d.loc[idx[:len(e)], 'airport'].to_numpy(), e.apt.to_numpy())
    E = np.concatenate([e.final.to_numpy(), rank.pred.to_numpy()]).astype(np.float32)
    assert np.isfinite(E).all() and np.isfinite(e.y).all()
    ep = np.full(len(d), np.nan, dtype=np.float32)
    ep[idx] = E
    cats = []
    vocab = {}
    for col in CAT_COLS:
        # Airport-qualified runway/stand identifiers avoid cross-airport collisions.
        s = d[col].astype('object').fillna('').astype(str)
        if col in ['RUNWAY', 'STAND']:
            s = d.airport + ':' + s
        values = sorted(s.unique())
        mapping = {v: i+1 for i, v in enumerate(values)}
        cats.append(s.map(mapping).to_numpy(dtype=np.int32))
        vocab[col] = values
    c = np.stack(cats, axis=1)
    save('movement_cat', c)
    save('target_idx', idx)
    save('movement_time', t.astype(np.int64))
    save('is_dep', dep)
    names = []
    nums = []
    def add(name, a, scale=1, limit=8):
        a = np.asarray(a, dtype=np.float32) / scale
        nums.extend([np.nan_to_num(np.clip(a, -limit, limit)), np.isnan(a).astype(np.float32)])
        names.extend([name, name + '_missing'])
    add('E_pred', ep, 1800, 80)
    for col in TIME_COLS:
        add(col + '_minus_movement', seconds(d[col])-t, 3600, 48)
    # Absolutely no departure block times survive this assignment.
    arr_block = np.where(dep, np.nan, seconds(d.BLOCK_TIME_UTC))
    add('arrival_taxi_in', arr_block-t, 1800, 8)
    hour = (t % 86400) / 86400 * 2*np.pi
    nums.extend([np.sin(hour).astype(np.float32), np.cos(hour).astype(np.float32), dep.astype(np.float32)])
    names.extend(['hour_sin','hour_cos','is_departure'])
    # Weekday only; no month/year id that can memorize held-out pairs.
    weekday = d.MVT_TIME_UTC.dt.dayofweek.to_numpy()
    nums.extend([np.sin(weekday/7*2*np.pi).astype(np.float32),np.cos(weekday/7*2*np.pi).astype(np.float32)])
    names.extend(['weekday_sin','weekday_cos'])
    num = np.stack(nums, axis=1).astype(np.float32)
    save('movement_num', num)
    log(f'tensors {num.shape}; categoricals {c.shape}')

    # Slots preserve relative time and cover runway queue, other departures,
    # airport arrivals and matching-stand arrivals. No departure labels.
    N = len(idx)
    nei = np.full((N,36), -1, dtype=np.int32)
    tp = t[idx]
    apt = c[:,0]
    qapt = apt[idx]
    qrw = c[idx,1]
    qstand = c[idx,2]
    def fill_slots(source_mask, source_key, query_key, before, after, offset):
        order = np.flatnonzero(source_mask)
        order = order[np.lexsort((t[order], source_key[order]))]
        keys, starts, counts = np.unique(source_key[order], return_index=True, return_counts=True)
        for key, start, count in zip(keys,starts,counts):
            q = np.flatnonzero(query_key == key)
            if not len(q): continue
            s = order[start:start+count]
            lo = np.searchsorted(t[s], tp[q], side='left')
            hi = np.searchsorted(t[s], tp[q], side='right')
            # Exact timestamp ties are excluded from departure self/neighbor slots.
            for j in range(before):
                pos = lo-1-j
                valid = pos>=0
                picked = s[np.maximum(pos,0)]
                valid &= np.abs(t[picked]-tp[q]) <= 3600
                nei[q[valid],offset+j] = picked[valid]
            for j in range(after):
                pos = hi+j
                valid = pos<count
                picked = s[np.minimum(pos,count-1)]
                valid &= np.abs(t[picked]-tp[q]) <= 3600
                nei[q[valid],offset+before+j] = picked[valid]
    fill_slots(dep,c[:,1],qrw,8,8,0)
    fill_slots(dep,apt,qapt,4,4,16)
    fill_slots(~dep,apt,qapt,4,4,24)
    # Missing stands are not considered a stand match.
    known_stand = d.STAND.notna().to_numpy() & d.STAND.astype('object').fillna('').ne('').to_numpy()
    fill_slots((~dep)&known_stand,c[:,2],qstand,2,2,32)
    for j in range(1,nei.shape[1]):
        dup = (nei[:,:j] == nei[:,j:j+1]).any(axis=1)
        nei[dup,j] = -1
    assert not (nei == idx[:,None]).any()
    save('neighbors', nei)
    log(f'neighbors valid mean={(nei>=0).sum(axis=1).mean():.2f}')

    # Own baseline features, all on the same label-free tensors as attention.
    own = num[idx].copy()
    xs = [own, c[idx].astype(np.float32)]
    xnames = names + CAT_COLS
    cat_indices = list(range(len(names),len(names)+len(CAT_COLS)))
    # Complete +/-60-minute aggregates, not just the sampled attention set.
    # Count/sum/sum-of-squares and maximum in selected groups are computed on E.
    group_specs = [('airport',apt),('runway',c[:,1]),('stand',c[:,2])]
    new = {}
    for group_name, key_arr in group_specs:
        qkeys = key_arr[idx]
        ds = np.flatnonzero(dep)
        order = ds[np.lexsort((t[ds],key_arr[ds]))]
        keys, starts, counts = np.unique(key_arr[order],return_index=True,return_counts=True)
        windows = [300,900,3600] if group_name != 'stand' else [900,3600]
        for w in windows:
            for side in ['before','after']:
                for stat in ['n','mean','sd','max','predicted_active_at_takeoff','predicted_active_at_own_block','block_order_inversions']:
                    new[f'{group_name}_{w}_{side}_{stat}'] = np.zeros(N,dtype=np.float32)
        for key,start,count in zip(keys,starts,counts):
            q = np.flatnonzero(qkeys==key)
            s = order[start:start+count]
            st = t[s]
            se = np.clip(ep[s],0,14400).astype(np.float64)
            sb = st-se
            cs = np.r_[0,np.cumsum(se)]
            cs2 = np.r_[0,np.cumsum(se**2)]
            qt = tp[q]
            qb = qt-np.clip(E[q],0,14400)
            for w in windows:
                for side in ['before','after']:
                    if side=='before':
                        lo=np.searchsorted(st,qt-w,side='left'); hi=np.searchsorted(st,qt,side='left')
                    else:
                        lo=np.searchsorted(st,qt,side='right'); hi=np.searchsorted(st,qt+w,side='right')
                    n=hi-lo
                    mean=(cs[hi]-cs[lo])/np.maximum(n,1)
                    sd=np.sqrt(np.maximum((cs2[hi]-cs2[lo])/np.maximum(n,1)-mean**2,0))
                    prefix=f'{group_name}_{w}_{side}_'
                    new[prefix+'n'][q]=n
                    new[prefix+'mean'][q]=mean
                    new[prefix+'sd'][q]=sd
                    # Vectorized slot scan over all positions in each temporal queue.
                    maxv=np.zeros(len(q)); active=np.zeros(len(q)); active_b=np.zeros(len(q)); inv=np.zeros(len(q))
                    for j in range(int(n.max(initial=0))):
                        valid=j<n
                        pos=np.minimum(lo+j,count-1)
                        maxv=np.maximum(maxv,np.where(valid,se[pos],0))
                        active+=valid&(sb[pos]<=qt)&(st[pos]>qt)
                        active_b+=valid&(sb[pos]<=qb)&(st[pos]>qb)
                        inv+=valid&((sb[pos]>qb) if side=='before' else (sb[pos]<qb))
                    new[prefix+'max'][q]=maxv
                    new[prefix+'predicted_active_at_takeoff'][q]=active
                    new[prefix+'predicted_active_at_own_block'][q]=active_b
                    new[prefix+'block_order_inversions'][q]=inv
        log(f'aggregates {group_name} ready')
    xs.append(np.stack(list(new.values()),axis=1))
    xnames.extend(new.keys())
    X = np.concatenate(xs,axis=1).astype(np.float32)
    save('X',X)
    meta=pd.DataFrame({'MVT_ID':target.MVT_ID,'E':np.r_[e.final.to_numpy(),rank.pred.to_numpy()],'y':np.r_[e.y.to_numpy(),np.full(len(rank),np.nan)],
                       'fold':np.r_[e.fold.to_numpy(),np.repeat('rank',len(rank))],
                       'apt':d.loc[idx,'airport'].to_numpy(), 'mo':np.r_[e.mo.to_numpy(),d.loc[idx[len(e):],'MVT_TIME_UTC'].dt.month.to_numpy()]})
    meta.to_parquet(CACHE/'meta.parquet',index=False)
    info={'n_train':len(e),'n_rank':len(rank),'n_movements':len(d),'num_names':names,'cat_names':CAT_COLS,
          'vocab_sizes':[len(vocab[x])+1 for x in CAT_COLS],'feature_names':xnames,'categorical_indices':cat_indices,
          'neighbor_slots':36,'mean_valid_neighbors':float((nei>=0).sum(axis=1).mean()),
          'departure_labels_in_features':False,'arrival_missing_block':int((~dep & ~np.isfinite(arr_block)).sum())}
    (CACHE/'info.json').write_text(json.dumps(info,indent=2))
    (CACHE/'vocab.json').write_text(json.dumps(vocab))
    log(f'prepared X={X.shape}; all matches and leakage assertions passed')

if __name__=='__main__': main()

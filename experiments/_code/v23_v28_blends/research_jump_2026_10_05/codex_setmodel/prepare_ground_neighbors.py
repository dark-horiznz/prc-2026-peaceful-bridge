"""Alternative 36-slot sets use arrival in-block order for current ground state."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import SOURCE,seconds
ROOT=Path(__file__).resolve().parent

def main():
    d=pd.read_parquet(SOURCE,columns=['MVT_ID','PHASE','ADEP','ADES','MVT_TIME_UTC','BLOCK_TIME_UTC','STAND'])
    dep=d.PHASE.eq('DEP').to_numpy();d['airport']=np.where(dep,d.ADEP,d.ADES)
    d=d.sort_values(['airport','MVT_TIME_UTC','MVT_ID']).reset_index(drop=True)
    idx=np.load(ROOT/'cache/target_idx.npy');meta=pd.read_parquet(ROOT/'cache/meta.parquet')
    assert np.array_equal(d.MVT_ID.to_numpy()[idx],meta.MVT_ID)
    dep=d.PHASE.eq('DEP').to_numpy();t=np.load(ROOT/'cache/movement_time.npy')
    block=np.where(dep,np.nan,seconds(d.BLOCK_TIME_UTC))
    c=np.load(ROOT/'cache/movement_cat.npy',mmap_mode='r')
    out=np.load(ROOT/'cache/neighbors.npy').copy()
    out[:,28:]=-1 # Keep runway16, other departures8, nearest previous landings4.
    def fill(source_key,query_key,start,known=None):
        valid=(~dep)&np.isfinite(block)
        if known is not None:valid &= known
        s=np.flatnonzero(valid)
        s=s[np.lexsort((block[s],source_key[s]))]
        keys,starts,counts=np.unique(source_key[s],return_index=True,return_counts=True)
        for key,st,n in zip(keys,starts,counts):
            q=np.flatnonzero(query_key==key)
            if not len(q):continue
            ss=s[st:st+n];bt=block[ss];qt=t[idx[q]]
            lo=np.searchsorted(bt,qt,side='left');hi=np.searchsorted(bt,qt,side='right')
            for j,offset in [(0,0),(1,1),(0,2),(1,3)]:
                pos=lo-1-j if offset<2 else hi+j
                ok=(pos>=0)&(pos<n);picked=ss[np.clip(pos,0,n-1)]
                ok&=(np.abs(block[picked]-qt)<=3600)&(np.abs(t[picked]-qt)<=3600)
                out[q[ok],start+offset]=picked[ok]
    fill(c[:,0],c[idx,0],28)
    known=d.STAND.notna().to_numpy()&d.STAND.astype('object').fillna('').ne('').to_numpy()
    fill(c[:,2],c[idx,2],32,known)
    for j in range(1,36):out[(out[:,:j]==out[:,j:j+1]).any(1),j]=-1
    np.save(ROOT/'cache/neighbors_ground.npy',out)
    print('ground-neighbor shape',out.shape,'valid mean',(out>=0).sum(1).mean(),flush=True)

if __name__=='__main__':main()

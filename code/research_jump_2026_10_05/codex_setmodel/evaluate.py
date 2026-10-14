"""Row-weighted, all-row and ordinary-row cross-month scoring."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent

def evaluate(corrections, name):
    meta=pd.read_parquet(ROOT/'cache/meta.parquet')
    meta=meta[meta.fold!='rank'].reset_index(drop=True)
    if isinstance(corrections,np.ndarray):
        assert len(corrections)==len(meta)
        corrections={name:corrections}
    y=meta.y.to_numpy(dtype=np.float64); ep=meta.E.to_numpy(dtype=np.float64)
    rows=[]
    groupings=[('overall','ALL',np.ones(len(meta),dtype=bool))]
    groupings += [('fold',f,meta.fold.eq(f).to_numpy()) for f in meta.fold.unique()]
    groupings += [('airport',a,meta.apt.eq(a).to_numpy()) for a in sorted(meta.apt.unique())]
    groupings += [('jan_jul_airport',a,(meta.apt.eq(a)&meta.fold.eq('1-7')).to_numpy()) for a in sorted(meta.apt.unique())]
    for group,key,mask in groupings:
        for subset in ['all','ordinary']:
            m=mask if subset=='all' else mask&(y<=7200)
            base=np.mean((ep[m]-y[m])**2)
            for model,corr in corrections.items():
                corr=np.asarray(corr)
                assert corr.shape==y.shape and np.isfinite(corr).all()
                for alpha in [1.0,0.5]:
                    mse=np.mean((ep[m]+alpha*np.clip(corr[m],-1800,1800)-y[m])**2)
                    rows.append(dict(group=group,key=key,subset=subset,model=model,alpha=alpha,n=int(m.sum()),
                                     E_mse=base,mse=mse,E_rmse=np.sqrt(base),rmse=np.sqrt(mse),
                                     improvement_pct=100*(base-mse)/base))
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/'results'/f'{name}_metrics.csv',index=False)
    print(frame[(frame.group=='overall')|((frame.group=='fold')&(frame.subset=='ordinary'))].to_string(index=False),flush=True)
    return frame

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');a=p.parse_args()
    cs={}
    for path in a.paths:
        d=pd.read_parquet(path)
        for col in d.columns:
            if col not in ['MVT_ID','fold']: cs[col]=d[col].to_numpy()
    evaluate(cs,'combined')

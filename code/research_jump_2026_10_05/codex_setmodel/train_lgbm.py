"""Six cross-month residual models, with no labels in predictor arrays."""
import os
os.environ.setdefault('OMP_NUM_THREADS','6')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import argparse,json,time,resource
import numpy as np
import pandas as pd
import lightgbm as lgb
from evaluate import evaluate
ROOT=Path(__file__).resolve().parent

def run(kinds,threads=6,trees=400):
    info=json.loads((ROOT/'cache/info.json').read_text())
    meta=pd.read_parquet(ROOT/'cache/meta.parquet').iloc[:info['n_train']].copy()
    X=np.load(ROOT/'cache/X.npy',mmap_mode='r')
    y=np.clip(meta.y.to_numpy()-meta.E.to_numpy(),-1800,1800)
    folds=meta.fold.to_numpy()
    own_n=len(info['num_names'])+len(info['cat_names'])
    out=meta[['MVT_ID','fold']].copy()
    for kind in kinds:
        existing=ROOT/'results'/f'{kind}_oof.parquet'
        if existing.exists():
            prior=pd.read_parquet(existing)
            assert np.array_equal(prior.MVT_ID,meta.MVT_ID)
            if np.isfinite(prior[kind]).all():
                out[kind]=prior[kind].to_numpy()
                evaluate({kind:out[kind].to_numpy()},kind)
                continue
        if kind=='control':
            xx=np.column_stack([meta.E.to_numpy(dtype=np.float32),X[:len(meta),len(info['num_names'])]])
            cats=[1];names=['E_pred','airport'];leaves=15
        else:
            xx=X[:len(meta),:own_n] if kind=='own_lgbm' else X[:len(meta)]
            cats=info['categorical_indices'];names=info['feature_names'][:xx.shape[1]];leaves=31
        corr=np.full(len(meta),np.nan,dtype=np.float32)
        for f in ['1-7','2-8','3-9','4-10','5-11','6-12']:
            start=time.monotonic();tr=folds!=f;va=~tr
            model=lgb.LGBMRegressor(n_estimators=trees,learning_rate=.04,num_leaves=leaves,
                min_child_samples=250,max_bin=63,reg_lambda=30,reg_alpha=1,
                colsample_bytree=.9,subsample=.85,subsample_freq=1,
                n_jobs=threads,verbosity=-1,random_state=20261006,deterministic=True,force_col_wise=True)
            model.fit(xx[tr],y[tr],categorical_feature=cats,feature_name=names)
            corr[va]=np.clip(model.predict(xx[va]),-1800,1800)
            model.booster_.save_model(str(ROOT/'models'/f'{kind}_{f}.txt'))
            imp=pd.DataFrame({'feature':names,'gain':model.booster_.feature_importance('gain')}).sort_values('gain',ascending=False)
            imp.to_csv(ROOT/'results'/f'{kind}_{f}_importance.csv',index=False)
            print(f'{kind} fold={f} train={tr.sum()} val={va.sum()} seconds={time.monotonic()-start:.1f} peak_rss_gb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.3f}',flush=True)
            # Checkpoint only completed held-out folds; final artifact requires all.
            np.save(ROOT/'results'/f'{kind}_partial.npy',corr)
        assert np.isfinite(corr).all()
        out[kind]=corr
        out[['MVT_ID','fold',kind]].to_parquet(ROOT/'results'/f'{kind}_oof.parquet',index=False)
        evaluate({kind:corr},kind)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kinds',nargs='+',default=['control','own_lgbm','aggregate_lgbm']);p.add_argument('--threads',type=int,default=6);p.add_argument('--trees',type=int,default=400)
    a=p.parse_args();run(a.kinds,a.threads,a.trees)

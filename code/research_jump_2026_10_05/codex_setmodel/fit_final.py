"""Fit the strongest qualifying correction locally; never submits anywhere."""
import os
os.environ.setdefault('OMP_NUM_THREADS','6')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,time,resource
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
from train_attention import BatchStore,make_model,fit,predict
ROOT=Path(__file__).resolve().parent

def main():
    selection=json.loads((ROOT/'results/selection.json').read_text())
    if selection is None:
        print('No qualifying model. Final artifacts not generated.',flush=True);return
    assert selection['ordinary_gain_pct']>=1 and selection['winning_folds']>=4
    kind=selection['model'];alpha=selection['alpha']
    assert not kind.endswith('_masked') and alpha in [1,.5]
    info=json.loads((ROOT/'cache/info.json').read_text())
    meta=pd.read_parquet(ROOT/'cache/meta.parquet');n=info['n_train']
    if kind in ['attention','own_nn','interaction_nn']:
        torch.set_num_threads(6);torch.set_num_interop_threads(1);torch.manual_seed(20261006)
        device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        store=BatchStore('neighbors_ground.npy' if kind=='interaction_nn' else 'neighbors.npy');model=make_model(info,kind).to(device)
        epochs=6
        if kind=='interaction_nn':epochs=json.loads((ROOT/'results/extra_config.json').read_text())['interaction_epochs']
        losses=fit(model,store,np.arange(n),device,epochs=epochs,batch=1024)
        raw=predict(model,store,np.arange(n,len(meta)),device)
        torch.save({'state_dict':model.state_dict(),'neighbors':kind!='own_nn','info':info,'epochs':epochs,'train_loss':losses},ROOT/'models'/f'{kind}_full.pt')
    else:
        X=np.load(ROOT/'cache/X.npy',mmap_mode='r');own_n=len(info['num_names'])+len(info['cat_names'])
        if kind=='control':
            xx=np.column_stack([meta.E.to_numpy(dtype=np.float32),X[:,len(info['num_names'])]])
            cats=[1];names=['E_pred','airport'];leaves=15
        else:
            xx=X[:,:own_n] if kind=='own_lgbm' else X
            cats=info['categorical_indices'];names=info['feature_names'][:xx.shape[1]];leaves=31
        y=np.clip(meta.y.to_numpy()[:n]-meta.E.to_numpy()[:n],-1800,1800)
        model=lgb.LGBMRegressor(n_estimators=400,learning_rate=.04,num_leaves=leaves,
            min_child_samples=250,max_bin=63,reg_lambda=30,reg_alpha=1,
            colsample_bytree=.9,subsample=.85,subsample_freq=1,n_jobs=6,
            verbosity=-1,random_state=20261006,deterministic=True,force_col_wise=True)
        model.fit(xx[:n],y,categorical_feature=cats,feature_name=names)
        raw=model.predict(xx[n:])
        model.booster_.save_model(str(ROOT/'models'/f'{kind}_full.txt'))
    corr=(alpha*np.clip(raw,-1800,1800)).astype(np.float32)
    rank=pd.DataFrame({'MVT_ID':meta.MVT_ID.iloc[n:].to_numpy(),'corr':corr})
    oof=pd.read_parquet(ROOT/'results'/f'{kind}_oof.parquet')
    assert np.array_equal(oof.MVT_ID,meta.MVT_ID.iloc[:n])
    final_oof=oof[['MVT_ID','fold']].copy();final_oof['corr']=(alpha*np.clip(oof[kind].to_numpy(),-1800,1800)).astype(np.float32)
    for frame in [rank,final_oof]:
        assert not frame.MVT_ID.duplicated().any() and np.isfinite(frame['corr']).all() and (np.abs(frame['corr'])<=1800).all()
    assert len(rank)==344841 and len(final_oof)==2085047
    rank.to_parquet(ROOT/'stacker_rank.parquet',index=False)
    final_oof.to_parquet(ROOT/'stacker_oof.parquet',index=False)
    manifest={**selection,'n_rank':len(rank),'n_oof':len(final_oof),'shrinkage_already_applied_to_corr':True,
              'rank_corr_mean':float(corr.mean()),'rank_corr_std':float(corr.std()),
              'peak_rss_gb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9,'local_only':True}
    (ROOT/'results/final_manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':main()

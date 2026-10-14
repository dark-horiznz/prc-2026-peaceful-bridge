import pandas as pd, numpy as np, lightgbm as lgb, time, sys
t0=time.time()
F=pd.read_parquet("<scratch>")
F=F[(F.split=='train')&F.y.notna()].copy()
F['is_copy']=((F.y-F.g_SCHED).abs()<=10)
O=F[(~F.is_copy)&(F.y.between(0,7200))&(F.aobt_missing==0)&(F.g_AOBT.between(0,3600))].copy()
for c in [c for c in O.columns if c.startswith('c_')]: O[c]=O[c].astype('category')
feats=[c for c in O.columns if c not in ['MVT_ID','split','period','y','apt','is_copy']]
va=O[O.period.isin([202501,202507])]; tr=O[~O.period.isin([202501,202507])]
rng=np.random.default_rng(0); tr=tr.iloc[rng.permutation(len(tr))[:int(sys.argv[1]) if len(sys.argv)>1 else 500000]]
print("train",len(tr),"val",len(va),"feats",len(feats),flush=True)
base=dict(objective='regression',learning_rate=0.06,num_leaves=127,min_data_in_leaf=200,feature_fraction=0.7,bagging_fraction=0.8,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=8,seed=3)
def fit(target_fn,inv_fn,params,tag,rounds=500):
    ytr=target_fn(tr); yva=target_fn(va)
    dtr=lgb.Dataset(tr[feats],ytr); dva=lgb.Dataset(va[feats],yva)
    m=lgb.train(params,dtr,rounds,valid_sets=[dva],callbacks=[lgb.early_stopping(60,verbose=False)])
    p=inv_fn(va,m.predict(va[feats],num_iteration=m.best_iteration))
    rmse=np.sqrt(((p-va.y)**2).mean())
    print(f"{tag:42s} iters={m.best_iteration:4d} val RMSE={rmse:7.2f}  [{time.time()-t0:.0f}s]",flush=True)
    return p
direct=lambda d:d.y.values; inv_d=lambda d,p:p
resid=lambda d:(d.y-d.g_AOBT).values; inv_r=lambda d,p:p+d.g_AOBT.values
p1=fit(direct,inv_d,base,"direct, standard")
p2=fit(resid,inv_r,base,"resid-on-AOBT, standard")
lin=dict(base,linear_tree=True,linear_lambda=1.0,learning_rate=0.06,num_leaves=63,min_data_in_leaf=400)
p3=fit(direct,inv_d,lin,"direct, linear_tree")
p4=fit(resid,inv_r,lin,"resid-on-AOBT, linear_tree")
for nm,pp in [("std blend (direct+resid)/2",(p1+p2)/2),("lin blend (direct+resid)/2",(p3+p4)/2),("all four",(p1+p2+p3+p4)/4),("std blend + lin blend 50/50",((p1+p2)/2+(p3+p4)/2)/2)]:
    print(f"{nm:42s} val RMSE={np.sqrt(((pp-va.y)**2).mean()):7.2f}")
va=va.assign(p_std=(p1+p2)/2,p_lin=(p3+p4)/2)
print(va.groupby('apt').apply(lambda g:pd.Series(dict(n=len(g),std=np.sqrt(((g.p_std-g.y)**2).mean()),lin=np.sqrt(((g.p_lin-g.y)**2).mean())))).round(1).to_string())

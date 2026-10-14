from exp import *
X=load_X()
allf=[c for c in X.columns if c not in META+['mo','fill']]
STAND=[c for c in allf if c.startswith('st_') or c in ('T_minus_stgap','proxy_minus_stgap1','gs_minus_stgap1')]
TIN=[c for c in allf if c.startswith('tin_') or c in ('arrfill_p60','arr_taxiing_at_T')]
SCHED_Q=['dep_since_sched','rdep_since_sched','apt30_gs_med']
base=[c for c in allf if c not in STAND+TIN+SCHED_Q]
print(len(allf),len(base))
res={}
for tag,f in [('base',base),('all',allf),('base+stand',base+STAND),('base+tin',base+TIN)]:
    oof,r,m=cv(X,f,tag=tag,subsample=0.5,rounds=600)
    res[tag]=r
    oof.to_parquet(f'oof_{tag}.parquet')
imp=pd.Series(m.feature_importance('gain'),index=m.feature_name()).sort_values(ascending=False)
print((imp/imp.sum()).head(40).round(4).to_string())

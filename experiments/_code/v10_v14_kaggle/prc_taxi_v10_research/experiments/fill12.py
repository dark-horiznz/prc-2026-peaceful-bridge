from exp import *
X=load_X()
allf=[c for c in X.columns if c not in META+['mo','fill']]
X['is_fill']=((X.y-X.g_SCHED).abs()<=10).astype(float)
tr_all=X[X.split=='train']
lb=pd.read_parquet('lirf_best_lomo.parquet')
pc=dict(BASE_PARAMS,objective='binary',learning_rate=0.05,num_leaves=127,min_data_in_leaf=200)
out=[]
for h in range(1,13):
    t0=time.time()
    tr=tr_all[tr_all.mo!=h]; va=tr_all[(tr_all.mo==h)&((tr_all.g_SCHED>3600)|tr_all.MVT_ID.isin(lb.MVT_ID))]
    m,p=fit_predict(tr[allf],tr.is_fill.values,va[allf],pc,500,CATS)
    o=va[['MVT_ID','y','apt','mo','aobt_missing','g_AOBT','g_SCHED','is_fill']].copy(); o['pf_global']=p
    out.append(o); print('month',h,f'{time.time()-t0:.0f}s',flush=True)
    pd.concat(out).to_parquet('fill12.parquet')
print('DONE')

# LOMO predictions for LIRF no-AOBT rows: fill prob, shift prob, direct regression. Saved for all training months.
exec(open('lirf.py').read().split("from sklearn.metrics")[0])
Lt=L[tr].copy(); Ft=F[tr]; y=Lt.y.values; gs=Lt.gs.values; dd=Ft.ddays.values
Lt['shift']=((Lt.fill==0)&(Lt.y>80000)).astype(int)
feats_small=['gs','lgs','fpat','sp','rwy','ddays','s_hour','t_hour']
pc=dict(n_estimators=200,learning_rate=0.03,num_leaves=7,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
pf=np.zeros(len(y)); ps=np.zeros(len(y)); pr=np.zeros(len(y)); pn=np.zeros(len(y))
for m in range(1,13):
    te=(Lt.mo==m).values
    if te.sum()==0: continue
    c=lgb.LGBMClassifier(**pc); c.fit(Ft.loc[~te,feats_small],Lt.fill[~te]); pf[te]=c.predict_proba(Ft.loc[te,feats_small])[:,1]
    ps[te&(dd>=1)]=Lt['shift'][(~te)&(dd>=1)].mean()
    r=lgb.LGBMRegressor(n_estimators=300,learning_rate=0.03,num_leaves=7,min_child_samples=30,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
    r.fit(Ft.loc[~te],y[~te]); pr[te]=r.predict(Ft.loc[te])
    # 'normal' regression for non-fill non-shift rows (small model, clipped)
    nn=(~te)&(Lt.fill.values==0)&(Lt['shift'].values==0)
    r2=lgb.LGBMRegressor(n_estimators=200,learning_rate=0.03,num_leaves=7,min_child_samples=30,verbose=-1)
    r2.fit(Ft.loc[nn],np.clip(y[nn],0,4000)); pn[te]=r2.predict(Ft.loc[te])
pd.DataFrame({'MVT_ID':Lt.MVT_ID.values,'mo':Lt.mo.values,'y':y,'gs':gs,'ddays':dd,'pf':pf,'ps':ps,'pr_direct':pr,'pn_normal':pn}).to_parquet('lirf_lomo.parquet')
print('saved', len(y))

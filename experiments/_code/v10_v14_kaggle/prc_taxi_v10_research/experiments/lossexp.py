from exp import *
X=load_X()
allf=[c for c in X.columns if c not in META+['mo','fill']]
X['is_fill']=((X.y-X.g_SCHED).abs()<=10).astype(float)
tr_all=X[X.split=='train']
res={}
for h in [1,7]:
    tr=tr_all[(tr_all.mo!=h)&(tr_all.is_fill==0)].sample(frac=0.3,random_state=1); va=tr_all[tr_all.mo==h]
    po=pd.read_parquet(f'oof_full_{h}.parquet').set_index('MVT_ID').loc[va.MVT_ID]
    pf=po.p_fill.values
    for name,obj,extra,tf,inv in [('L2','regression',{},lambda y:y,lambda p:p),
                                  ('Huber300','huber',{'alpha':300.},lambda y:y,lambda p:p),
                                  ('L1','regression_l1',{},lambda y:y,lambda p:p),
                                  ('L2-log','regression',{},lambda y:np.log1p(y),lambda p:np.expm1(p)),
                                  ('Tweedie','tweedie',{'tweedie_variance_power':1.5},lambda y:y,lambda p:p)]:
        t0=time.time()
        P=dict(BASE_PARAMS,objective=obj,learning_rate=0.08,**extra)
        m,p=fit_predict(tr[allf],tf(tr.y.clip(1,7200).values),va[allf],P,600,CATS)
        p=inv(p); mix=pf*va.g_SCHED.values+(1-pf)*p
        nf=va.is_fill.values==0; fin=va.aobt_missing.values==0
        r=res.setdefault(name,{'e_nf':[], 'e_mix':[], 'e_mix_clean':[]})
        r['e_nf'].append(((va.y.values-p)[nf&fin&(va.y.values<=7200)])**2)
        r['e_mix'].append((va.y.values-mix)**2)
        r['e_mix_clean'].append(((va.y.values-mix)[va.y.values<=7200])**2)
        print(h,name,f'{time.time()-t0:.0f}s',flush=True)
for name,r in res.items():
    print(f"{name:8s} normal-rows RMSE {np.sqrt(np.concatenate(r['e_nf']).mean()):.2f}  mix RMSE(all) {np.sqrt(np.concatenate(r['e_mix']).mean()):.2f}  mix RMSE(y<=7200) {np.sqrt(np.concatenate(r['e_mix_clean']).mean()):.2f}")

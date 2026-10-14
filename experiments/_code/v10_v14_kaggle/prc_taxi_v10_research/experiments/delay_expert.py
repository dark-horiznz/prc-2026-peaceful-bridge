from exp import *
X=load_X()
allf=[c for c in X.columns if c not in META+['mo','fill']]
tr_all=X[(X.split=='train')&(X.g_SCHED>3600)]
print("delay population train rows", len(tr_all), " rank rows", ((X.split=='rank')&(X.g_SCHED>3600)).sum())
X['ga_minus_gs']=X.g_AOBT-X.g_SCHED
feats=allf
P=dict(BASE_PARAMS,learning_rate=0.03,num_leaves=63,min_data_in_leaf=50,lambda_l2=50,num_threads=4)
out=[]
for h in range(1,13):
    tr=tr_all[tr_all.mo!=h]; va=tr_all[tr_all.mo==h]
    r={}
    for clip in [7200,30000,200000]:
        m,p=fit_predict(tr[feats],tr.y.clip(0,clip).values,va[feats],P,800,CATS)
        r[f'exp{clip}']=p
    o=va[['MVT_ID','y','apt','mo','aobt_missing','g_AOBT','g_SCHED']].copy()
    for k,v in r.items(): o[k]=v
    out.append(o); print('month',h,'done',flush=True)
o=pd.concat(out); o.to_parquet('oof_delay_expert.parquet')
for c in ['exp7200','exp30000','exp200000']:
    e=(o.y-o[c])**2
    print(c, 'SSE 1e9', round(e.sum()/1e9,2), 'by month', [round(e[o.mo==m].sum()/1e9,2) for m in range(1,13)])

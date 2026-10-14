import pandas as pd, numpy as np, json
from load import load_all
pd.set_option('display.width',250); pd.set_option('display.max_rows',100)
r=pd.read_parquet('rank_pred_components.parquet')
# base error variance by airport x missing from Jan/Jul OOF, excluding rows where fill-uncertainty dominates
o=pd.concat([pd.read_parquet(f'oof_full_{h}.parquet') for h in (1,7)])
nb=0.5*o.normal_resid+0.5*o.normal7200
o['fillvar']=o.p_fill*(1-o.p_fill)*(o.g_SCHED-nb)**2
o['e2']=(o.y-o.mix_blend)**2
calm=o[(o.fillvar<1e5)&(o.y<=7200)]
base=calm.groupby(['apt','aobt_missing']).e2.mean()
r['base_var']=[base.get((a,m),base.mean()) for a,m in zip(r.apt,r.aobt_missing)]
r['fill_var']=r.p_fill*(1-r.p_fill)*(r.g_SCHED-r.normal)**2
rule=r.rule=='rome_gs_rule'
# Rome rule rows: historical outcome mix for gs>14000: fill .79 / +1day .08 / normal .13
r.loc[rule,'fill_var']=0.13*(r.g_SCHED[rule]-r.normal[rule])**2+0.08*(87600-r.g_SCHED[rule])**2
ds=r.rule=='day_shift_hedge'
r.loc[ds,'fill_var']=0.6*0.4*(r.g_AOBT[ds]-r.normal[ds])**2
r['exp_se']=r.base_var+r.fill_var
N=len(r)
print("expected MSE", r.exp_se.mean(), "-> expected RMSE", np.sqrt(r.exp_se.mean()))
print("  of which base", r.base_var.mean(), " anomaly", r.fill_var.mean())
r=r.sort_values('exp_se',ascending=False)
tot=r.exp_se.sum()
print("share of expected SSE: top10",r.exp_se.head(10).sum()/tot,"top100",r.exp_se.head(100).sum()/tot,"top1000",r.exp_se.head(1000).sum()/tot)
df=load_all(); d=df[(df.PHASE=='DEP')&(df.split=='rank')][['MVT_ID','FLIGHT','MVT_TIME_UTC','SCHED_TIME_UTC']]
t=r.head(25).merge(d,on='MVT_ID')
print(t[['MVT_ID','apt','FLIGHT','aobt_missing','rule','g_SCHED','g_AOBT','normal','p_fill','pred','exp_se']].round(2).to_string())
seg=np.select([r.rule.eq('rome_gs_rule'),r.rule.eq('day_shift_hedge'),r.apt.eq('LIRF')&r.aobt_missing.eq(1),r.apt.eq('LIRF'),r.aobt_missing.eq(1)],
              ['Rome no-AOBT gs>14k (rule)','day-shift hedge','Rome no-AOBT other','Rome with AOBT','Other no-AOBT'],'Other with AOBT')
s=r.groupby(seg).agg(n=('exp_se','size'),exp_sse=('exp_se','sum')); s['share']=s.exp_sse/tot; s['exp_rmse']=np.sqrt(s.exp_sse/s.n)
print(s.drop(columns='exp_sse').round(3).to_string())
json.dump({'exp_mse':float(r.exp_se.mean()),'seg':s.drop(columns='exp_sse').to_dict('index'),
           'top':t[['MVT_ID','apt','FLIGHT','rule','g_SCHED','g_AOBT','normal','p_fill','pred','exp_se']].head(15).to_dict('records')},open('census.json','w'),indent=1,default=float)

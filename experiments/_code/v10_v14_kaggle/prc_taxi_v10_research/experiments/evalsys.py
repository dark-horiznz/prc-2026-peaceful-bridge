import pandas as pd, numpy as np, json, sys
o=pd.read_parquet(sys.argv[1] if len(sys.argv)>1 else 'oof_mix_1_7.parquet')
lm=pd.read_parquet('lirf_lomo.parquet')
o=o.merge(lm[['MVT_ID','pf','ps','pr_direct','pn_normal','ddays']],on='MVT_ID',how='left')
isL=o.pf.notna().values
def rep(p,name):
    e2=(o.y.values-p)**2; miss=o.aobt_missing.values==1
    r={'all':np.sqrt(e2.mean()),'finite':np.sqrt(e2[~miss].mean()),'missing':np.sqrt(e2[miss].mean()),
       'LIRFmiss_SSE1e9':e2[isL].sum()/1e9}
    for m in sorted(o.mo.unique()): r[f'm{m}']=np.sqrt(e2[o.mo.values==m].mean())
    print(f"{name:38s}", json.dumps({k:round(float(v),2) for k,v in r.items()}))
    return p
gs=o.g_SCHED.values
A=rep(o.direct4k.values,'direct4k')
rep(np.where(isL&(gs>14000),gs,o.direct4k.values),'direct4k + V7 Rome rule')
B=rep(o.mix.values,'global fill-mix')
rep(np.where(isL&(gs>14000),gs,o.mix.values),'fill-mix + V7 Rome rule')
nrm=o.normal.values
pf=np.minimum(o.pf.values,1-o.ps.fillna(0).values); ps=o.ps.fillna(0).values; dd=o.ddays.fillna(0).values
lmix=pf*gs+ps*(86400*dd+nrm)+(1-pf-ps)*nrm
C=np.where(isL,0.5*lmix+0.5*o.pr_direct.values,o.mix.values)
rep(C,'fill-mix + Rome special (0.5mix+0.5reg)')
rep(np.where(isL,lmix,o.mix.values),'fill-mix + Rome special (mix only)')
o['sys']=C; o.to_parquet('oof_sys.parquet')

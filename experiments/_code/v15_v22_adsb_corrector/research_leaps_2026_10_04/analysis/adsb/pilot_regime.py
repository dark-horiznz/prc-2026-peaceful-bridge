import pandas as pd, numpy as np
pd.set_option('display.width',200)
D=pd.read_parquet("pilot_matched.parquet")           # matched departures with adsb stats
A=pd.read_parquet("<scratch>")
dep=A[(A.PHASE=='DEP')&(A.split=='train')&(A.MVT_TIME_UTC.dt.strftime('%Y-%m-%d')=="2025-01-15")].copy()
dep['apt']=dep.ADEP.astype(str); dep['mvt_ts']=(dep.MVT_TIME_UTC-pd.Timestamp("1970-01-01")).dt.total_seconds()
V=pd.read_parquet("<project_root>/prc_taxi_v10_research/outputs/kaggle_v11/validation_oof.parquet")[['MVT_ID','pred','n']]
dep=dep.merge(V,on='MVT_ID',how='left'); dep['y']=dep.TAXITIME_SEC
dep=dep[dep.y.between(60,7200)].copy()
dep['res']=dep.y-dep.pred
# usable neighbours: stationary-first tracks, ADS-B taxi estimate = MVT - last stationary sample
use=D[D.cov_stat&D.y.between(60,7200)][['MVT_ID','apt','mvt_ts','adsb_taxi_laststat','pred']].copy()
use['nres']=use.adsb_taxi_laststat-use.pred     # neighbour's "ADS-B-measured residual vs our model"
rows=[]
for ap,g in dep.groupby('apt'):
    u=use[use.apt==ap]
    if len(u)<20: continue
    ut=u.mvt_ts.values; ur=u.nres.values; uid=u.MVT_ID.values
    for W in [1800,3600,7200]:
        out=np.full(len(g),np.nan)
        for k,(t,mid) in enumerate(zip(g.mvt_ts.values,g.MVT_ID.values)):
            m=(np.abs(ut-t)<=W)&(uid!=mid)
            if m.sum()>=3: out[k]=np.median(ur[m])
        g=g.assign(**{f'nb{W}':out})
    rows.append(g)
G=pd.concat(rows)
for W in [1800,3600,7200]:
    h=G[G[f'nb{W}'].notna()]
    print(f"window +-{W/60:.0f}min: rows with >=3 usable neighbours: {len(h)} / {len(G)} ({len(h)/len(G):.0%});  corr(residual, neighbour ADS-B residual)= {np.corrcoef(h.res,h[f'nb{W}'])[0,1]:.3f}")
    for ap,hh in h.groupby('apt'):
        print(f"    {ap}: n={len(hh)} corr={np.corrcoef(hh.res,hh[f'nb{W}'])[0,1]:.3f}  slope={np.polyfit(hh[f'nb{W}'],hh.res,1)[0]:.2f}")
# value: CV improvement for rows WITHOUT own usable track
h=G[G.nb3600.notna()].copy()
own=set(use.MVT_ID)
h['own']=h.MVT_ID.isin(own)
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
sub=h[~h.own]
X=sub[['pred','nb3600']].values; y=sub.y.values
oof=np.zeros(len(sub))
for tr,te in KFold(5,shuffle=True,random_state=1).split(X):
    oof[te]=Ridge(alpha=1.0).fit(X[tr],y[tr]).predict(X[te])
print("\nRows WITHOUT own track but with neighbour signal (+-60 min): n=",len(sub),
      " RMSE pred:",round(np.sqrt(((sub.pred-sub.y)**2).mean()),1)," CV blend:",round(np.sqrt(((oof-y)**2).mean()),1),
      " MSE reduction: %.1f%%"%(100*(1-((oof-y)**2).mean()/((sub.pred-sub.y)**2).mean())))

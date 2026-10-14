import pandas as pd, numpy as np
exec(open("lirf_hedge_loo.py").read().split("res={}")[0])   # reuse data prep + band_pred
rows=[]
for i,row in tr.iterrows():
    p0=row.D; p2=band_pred(tr.drop(i),row,True,1.0)
    # month-fold LOMO variant
    m=tr[tr.MVT_TIME_UTC.dt.month!=row.MVT_TIME_UTC.month]
    p2m=band_pred(m,row,True,1.0)
    rows.append(dict(b=row.b,cls=row.cls,D=row.D,y=row.y,se0=(row.y-p0)**2,se2=(row.y-p2)**2,se2m=(row.y-p2m)**2))
R=pd.DataFrame(rows)
g=R.groupby('b').agg(n=('y','size'),echo=('cls',lambda s:(s=='echo').sum()),p24=('cls',lambda s:(s=='p24').sum()),norm=('cls',lambda s:(s=='norm').sum()),SSE_allin=('se0','sum'),SSE_R2_LOO=('se2','sum'),SSE_R2_LOMO=('se2m','sum'))
g['chg_LOO%']=(100*(g.SSE_R2_LOO/g.SSE_allin-1)).round(1); g['chg_LOMO%']=(100*(g.SSE_R2_LOMO/g.SSE_allin-1)).round(1)
g.index=['14.4-20k','20-30k','30-50k','50k+']
print(g.to_string())
print("\nTOTAL: all-in %.3e | R2 LOO %.3e (%.1f%%) | R2 LOMO %.3e (%.1f%%)"%(R.se0.sum(),R.se2.sum(),100*(R.se2.sum()/R.se0.sum()-1),R.se2m.sum(),100*(R.se2m.sum()/R.se0.sum()-1)))
# variant: hedge only in 50k+ band (toward +24h); leave <50k all-in
mask=R.b==3
se_mix_loo=np.where(mask,R.se2,R.se0); se_mix_lomo=np.where(mask,R.se2m,R.se0)
print("hedge only 50k+:   LOO %.1f%%   LOMO %.1f%%"%(100*(se_mix_loo.sum()/R.se0.sum()-1),100*(se_mix_lomo.sum()/R.se0.sum()-1)))

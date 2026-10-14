import pandas as pd, numpy as np
F=pd.read_parquet("<scratch>",columns=['MVT_ID','split','period','apt','y','g_AOBT','c_stand_rwy','c_rwy','aobt_sec_nonzero','T_sec','g_SCHED'])
F=F[(F.split=='train')&F.g_AOBT.notna()&F.y.notna()].copy()
F['err']=F.y-F.g_AOBT
print("overall: share of rows with g_AOBT in [0,3600]:",round(((F.g_AOBT>=0)&(F.g_AOBT<=3600)).mean(),3))
for a,g in F.groupby('apt'):
    g=g[(g.g_AOBT>=0)&(g.g_AOBT<=3600)]
    vc=g.g_AOBT.round().value_counts(normalize=True)
    top=vc.head(5)
    # share of rows within 'plateau' (mass at most frequent 20 values)
    top20=vc.head(20).sum()
    corr=np.corrcoef(g.g_AOBT,g.y.clip(0,3600))[0,1]
    ex=(g.err).abs()
    print(f"{a}: n={len(g):7d} corr(proxy,y)={corr:.3f} | top-5 proxy values {dict((int(k),round(v,3)) for k,v in top.items())} top20 mass={top20:.3f} | frac |err|<=60s={np.mean(ex<=60):.3f}  <=300s={np.mean(ex<=300):.3f}  mean err={g.err.mean():.0f}")
# discreteness: how much of g_AOBT mass sits on multiples of 60? (aobt minute-rounded; T has seconds)
print("\nshare of AOBT_3 on whole minute:",round(1-F.aobt_sec_nonzero.mean(),3))
# per airport: conditional mean of y given g_AOBT bins (monotonic?) -> show slope in the 'plateau' vs elsewhere
for a in ['EDDM','LTFM','EDDF','EGLL']:
    g=F[(F.apt==a)&(F.g_AOBT>=0)&(F.g_AOBT<=3600)]
    b=pd.cut(g.g_AOBT,[0,300,420,540,660,780,900,1200,1800,3600],include_lowest=True)
    t=g.groupby(b,observed=True).agg(n=('y','size'),ymean=('y','mean'),ystd=('y','std'))
    print("\n",a); print(t.round(0).to_string())

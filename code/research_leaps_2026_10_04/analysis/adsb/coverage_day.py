import sys, numpy as np, pandas as pd
DAY=sys.argv[1]; ADSB=sys.argv[2]
pts=pd.read_parquet(ADSB)
t_lo=pd.Timestamp(DAY,tz="UTC").timestamp()-3600; t_hi=t_lo+86400+7200
pts=pts[(pts.ts>=t_lo)&(pts.ts<t_hi)]
alt=pts.alt.values; gs=pts.gs.values
pts["surf"]=(alt==-1)|((alt<=100)&(np.nan_to_num(gs,nan=99)<40))
A=pd.read_parquet("<scratch>")
split='rank' if DAY>='2026' else 'train'
dep=A[(A.PHASE=="DEP")&(A.split==split)&(A.MVT_TIME_UTC.dt.strftime("%Y-%m-%d")==DAY)].copy()
dep["apt"]=dep.ADEP.astype(str); dep["mvt_ts"]=(dep.MVT_TIME_UTC-pd.Timestamp("1970-01-01")).dt.total_seconds()
cs=lambda s:s.astype(object).fillna("").astype(str).str.upper().str.replace(r"[^A-Z0-9]","",regex=True)
dep["cs_norm"]=cs(dep.FLIGHT); dep["cs_nm"]=cs(dep.CALLSIGN_f)
runs=[]
for (hexid,ap),g in pts.groupby(["hex","airport"],sort=False):
    g=g.sort_values("ts"); ts=g.ts.values; surf=g.surf.values; gsv=g.gs.values; csg=g.callsign.values
    n=len(g); i=0
    while i<n:
        if not surf[i]: i+=1; continue
        j=i+1
        while j<n and surf[j] and ts[j]-ts[j-1]<=1200: j+=1
        to=False
        if j<n and (not surf[j]) and ts[j]-ts[j-1]<=120 and (np.isnan(gsv[j]) or gsv[j]>=40): to=True
        if gsv[j-1]>=40: to=True
        if to:
            cs_run=next((c for c in csg[i:j][::-1] if isinstance(c,str) and c),None)
            runs.append(dict(ap=ap,t_end=ts[j-1],ts=ts[i:j],gs=gsv[i:j],cs=None if cs_run is None else "".join(ch for ch in cs_run.upper() if ch.isalnum())))
        i=j
R=pd.DataFrame([{k:v for k,v in r.items() if k not in("ts","gs")} for r in runs])
pairs=[]
for ap,d in dep.groupby("apt"):
    rr=R[R.ap==ap]
    if rr.empty: continue
    te=rr.t_end.values; idx=rr.index.values; o=np.argsort(te); te_s=te[o]; idx_s=idx[o]
    for k,row in d.iterrows():
        a,b=np.searchsorted(te_s,[row.mvt_ts-180,row.mvt_ts+180])
        for q in range(a,b):
            ri=idx_s[q]; csm=(R.at[ri,"cs"] is not None) and (R.at[ri,"cs"] in (row.cs_norm,row.cs_nm))
            pairs.append((not csm,abs(te_s[q]-row.mvt_ts),k,ri))
pairs.sort(key=lambda t:(t[0],t[1]))
used_d,used_r,match=set(),set(),{}
for nocs,dt_,k,ri in pairs:
    if k in used_d or ri in used_r: continue
    used_d.add(k); used_r.add(ri); match[k]=(ri,nocs)
rows=[]
for k,(ri,nocs) in match.items():
    r=runs[ri]; ts,g=r["ts"],np.where(np.isnan(r["gs"]),99,r["gs"])
    stat_first=g[0]<=1.5; mv=np.flatnonzero(g>2.5)
    rows.append(dict(idx=k,usable=bool(stat_first and len(mv)>0),stat_first=bool(stat_first),first_moving=bool(g[0]>2.5),n_pts=len(ts),cs_match=not nocs))
M=pd.DataFrame(rows).set_index("idx")
D=dep.join(M,how="left")
D[["usable","stat_first","first_moving","cs_match"]]=D[["usable","stat_first","first_moving","cs_match"]].fillna(False)
D["matched"]=D.index.isin(M.index)
out=D.groupby("apt").agg(dep=("apt","size"),matched=("matched","mean"),stationary_start=("stat_first","mean"),usable=("usable","mean"),callsign_confirmed=("cs_match","mean")).round(3)
out.loc["ALL"]=[len(D),D.matched.mean(),D.stat_first.mean(),D.usable.mean(),D.cs_match.mean()]
print(f"DAY {DAY}  split={split}  departures={len(D)}"); print(out.to_string())
cov6=D[D.apt.isin(['EDDF','EDDM','EGLL','EHAM','LEBL','LSZH'])]
print("six covered airports: usable share =",round(cov6.usable.mean(),3)," ; all-airport usable share=",round(D.usable.mean(),3))

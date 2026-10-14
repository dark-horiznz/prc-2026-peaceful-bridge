import pandas as pd, numpy as np
O="<project_root>/prc_taxi_v10_research/outputs/"
v=pd.read_parquet(O+"kaggle_v11/validation_oof.parquet")
r=pd.read_parquet(O+"blend_v13/rank_components_v13.parquet")
v['se']=(v.y-v.pred)**2
N=len(v); tot=v.se.sum()
print("val rows",N,"RMSE",np.sqrt(tot/N))
# populations
v['grp']=np.where(v.y>7200,'tail>2h',np.where(v.aobt_missing==1,'missingNM<=2h','NMpresent<=2h'))
g=v.groupby('grp').agg(n=('y','size'),sse=('se','sum'))
g['share_rows']=g.n/N; g['share_sse']=g.sse/tot; g['rmse']=np.sqrt(g.sse/g.n)
print(g.round(4).to_string())
# by airport
a=v.groupby('apt').agg(n=('y','size'),sse=('se','sum'))
a['rmse']=np.sqrt(a.sse/a.n); a['sse_share']=a.sse/tot; a['row_share']=a.n/N
# ordinary rows (<=7200, not missing)
o=v[(v.y<=7200)&(v.aobt_missing==0)]
ao=o.groupby('apt').agg(n_o=('y','size'),sse_o=('se','sum'))
ao['rmse_o']=np.sqrt(ao.sse_o/ao.n_o)
a=a.join(ao)
a['ord_sse_share_of_total']=a.sse_o/tot
# ranking mix
rm=r.groupby('apt').size().rename('n_rank')
a=a.join(rm)
a['rank_share']=a.n_rank/a.n_rank.sum()
print(a.round(4).to_string())
cov=['EDDF','EDDM','EGLL','EHAM','LEBL','LSZH']; part=['LEMD']
print("\nSSE share (all rows) covered6:",round(a.loc[cov,'sse'].sum()/tot,3)," +LEMD:",round(a.loc[cov+part,'sse'].sum()/tot,3))
print("ORDINARY SSE share of total: covered6:",round(a.loc[cov,'sse_o'].sum()/tot,3)," LEMD:",round(a.loc['LEMD','sse_o']/tot,3)," uncovered(LFPG,LIRF,LTFM):",round(a.loc[['LFPG','LIRF','LTFM'],'sse_o'].sum()/tot,3))
print("rank row share covered6:",round(a.loc[cov,'row_share'].sum(),3), " rank-set share:",round(a.loc[cov,'rank_share'].sum(),3))
# SSE if monsters removed
top=v.nlargest(10,'se'); print("\ntop10 rows:",top[['apt','y','pred','mo']].assign(se=top.se.round(0)).to_string())
print("top2 share", v.nlargest(2,'se').se.sum()/tot, "top10", v.nlargest(10,'se').se.sum()/tot, "top50",v.nlargest(50,'se').se.sum()/tot, "top150",v.nlargest(150,'se').se.sum()/tot)
# what RMSE would be with top-k removed (using the full N)
for k in [2,10,50,150]:
    print(k, "RMSE without top-k rows:", round(np.sqrt((tot-v.nlargest(k,'se').se.sum())/N),1))
# Rank-set composition of risky rows
print("\nranking set: aobt_missing rate",r.aobt_missing.mean().round(4)," by apt:",r.groupby('apt').aobt_missing.mean().round(4).to_dict())
print("val set:     aobt_missing rate",v.aobt_missing.mean().round(4)," by apt:",v.groupby('apt').aobt_missing.mean().round(4).to_dict())
a.to_csv("budget_by_airport.csv")

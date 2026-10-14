import pandas as pd, numpy as np
O="<project_root>/prc_taxi_v10_research/outputs/"
v=pd.read_parquet(O+"kaggle_v11/validation_oof.parquet")
v['is_copy']=(v.y-v.g_SCHED).abs()<=10
N=len(v); tot=((v.y-v.pred)**2).sum()
o=v[(~v.is_copy)&(v.y<=7200)]
print("ordinary non-copy rows:",len(o), " RMSE(pred)=",round(np.sqrt(((o.y-o.pred)**2).mean()),1)," RMSE(n)=",round(np.sqrt(((o.y-o.n)**2).mean()),1))
rows=[]
for a,g in o.groupby('apt'):
    se_p=((g.y-g.pred)**2).sum(); se_n=((g.y-g.n)**2).sum()
    rows.append((a,len(g),np.sqrt(se_p/len(g)),np.sqrt(se_n/len(g)),(se_p-se_n)/N, (se_p-se_n)/se_p))
df=pd.DataFrame(rows,columns=['apt','n','rmse_pred','rmse_n','penalty_MSE_overall','penalty_frac_of_ord_sse']).sort_values('penalty_MSE_overall',ascending=False)
print(df.round(2).to_string(index=False))
print("total assembly penalty on ordinary rows, in overall-MSE units:", round(((o.y-o.pred)**2).sum()/N-((o.y-o.n)**2).sum()/N,1))
# gain on copy rows
c=v[v.is_copy]
print("copy rows:",len(c)," share",round(len(c)/N,4)," SSE(pred)/N=",round(((c.y-c.pred)**2).sum()/N,1)," SSE(n)/N=",round(((c.y-c.n)**2).sum()/N,1))
print("copy rows by airport (n, share of airport rows):")
print(pd.concat([c.groupby('apt').size().rename('copy_n'),v.groupby('apt').size().rename('n')],axis=1).assign(rate=lambda d:(d.copy_n/d.n).round(4)).to_string())
# detector sharpness: AUC for copy
from sklearn.metrics import roc_auc_score
for a,g in v.groupby('apt'):
    if g.is_copy.nunique()>1: print(a,"AUC copy:",round(roc_auc_score(g.is_copy,g.p),3),"  copy rate",round(g.is_copy.mean(),4))

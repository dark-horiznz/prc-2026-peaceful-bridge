import pandas as pd, numpy as np
f=pd.read_parquet('fill12.parquet'); lb=pd.read_parquet('lirf_best_lomo.parquet')
m=lb.merge(f[['MVT_ID','pf_global']],on='MVT_ID')
y=m.y.values; gs=m.gs.values; dd=m.ddays.values; ps=m.ps.values; mo=m.mo.values
nrm=1150.
def mix(p): p=np.minimum(p,1-ps); return p*gs+ps*(86400*dd+nrm)+(1-p-ps)*nrm
def mix2(p): return p*gs+(1-p)*nrm
V={'old V7 rule (gs>14k else normal)':np.where(gs>14000,gs,nrm),
   'global clf mix (no shift)':mix2(m.pf_global.values),
   'rule>14k else global clf mix':np.where(gs>14000,gs,mix2(m.pf_global.values)),
   'rule>14k else global clf mix+shift':np.where(gs>14000,gs,mix(m.pf_global.values)),
   'rule>14k else Rome clf mix+shift':np.where(gs>14000,gs,mix(m.pf.values)),
   'rule>14k else avg(global,Rome) mix+shift':np.where(gs>14000,gs,mix(0.5*m.pf.values+0.5*m.pf_global.values))}
from sklearn.metrics import log_loss
fill=(np.abs(y-gs)<=10).astype(int)
print('logloss Rome clf',round(log_loss(fill,m.pf.clip(1e-4,1-1e-4)),4),' global clf',round(log_loss(fill,m.pf_global.clip(1e-4,1-1e-4)),4),' avg',round(log_loss(fill,(0.5*m.pf+0.5*m.pf_global).clip(1e-4,1-1e-4)),4))
for k,v in V.items():
    e=(y-v)**2
    per=[round(e[mo==i].sum()/1e9,1) for i in range(1,13)]
    wins=None
    print(f"{k:42s} SSE {e.sum()/1e9:6.2f}  Jan+Jul {e[(mo==1)|(mo==7)].sum()/1e9:5.2f}  months {per}")

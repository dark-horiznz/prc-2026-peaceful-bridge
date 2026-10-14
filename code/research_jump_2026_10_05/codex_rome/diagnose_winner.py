#!/usr/bin/env python3
"""Subgroup SSE and feature-gain diagnostics; no model fitting."""
import pandas as pd,numpy as np,json
from pathlib import Path
from sklearn.metrics import roc_auc_score
from evaluate_rome_features import prepare

def main():
    _,d,_=prepare();q=pd.read_parquet('compact_stage2_oof_predictions.parquet').set_index('MVT_ID').reindex(d.MVT_ID)
    base=(d.p_sse*d.g+(1-d.p_sse)*d.n-d.y)**2;rows=[]
    for model in ['fallback_nm_gated_sse','fallback_stand_only_sse']:
        p=q[model].to_numpy();err=(p*d.g+(1-p)*d.n-d.y)**2
        for sub,mask in [('NM_missing',d.nm.eq(0)),('NM_present',d.nm.eq(1)),('NM_missing_delayed',d.nm.eq(0)&(d.g>1200))]:
            rows.append({'model':model,'subset':sub,'rows':int(mask.sum()),'base_sse':float(base[mask].sum()),'new_sse':float(err[mask].sum()),'gain_pct':float(100*(1-err[mask].sum()/base[mask].sum())),'sse_saved':float((base[mask]-err[mask]).sum()),'auc':roc_auc_score(d.cp[mask],p[mask]),'base_auc':roc_auc_score(d.cp[mask],d.p_sse[mask])})
        chunks=[]
        for i in range(1,7):
            a=pd.read_csv(f'importance_{model[:-4]}_{i}.csv');chunks.append(a[a.feature.str.startswith(('nm_gate_','fallback_stand_arr_'))])
        pd.concat(chunks).groupby('feature')[['log_gain','sse_gain']].sum().sort_values('sse_gain',ascending=False).to_csv(model+'_feature_importance.csv')
    pd.DataFrame(rows).to_csv('winner_subgroups.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
    # Context available in rank and train; features involve ARR only.
    x,_,_=prepare();coverage=x.groupby([x.split,x.MVT_TIME_UTC.dt.to_period('M').astype(str)]).agg(rows=('MVT_ID','size'),NM_missing=('nm',lambda v:int((v==0).sum())),fallback_found=('fallback_stand_arr_found','sum'))
    coverage.to_csv('winner_context_coverage.csv');print(coverage.to_string())
if __name__=='__main__':main()

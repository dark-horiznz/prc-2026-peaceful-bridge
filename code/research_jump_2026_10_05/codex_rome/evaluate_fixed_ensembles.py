#!/usr/bin/env python3
"""Predeclared 50:50 probability ensembles; no OOF-based training or weight tuning.
Availability-only ensemble is a control for generic model variance reduction.
"""
from pathlib import Path
import pandas as pd,numpy as np
from evaluate_rome_features import prepare,metric,summarize,FOLDS

def main():
    _,d,_=prepare();pout=pd.DataFrame({'MVT_ID':d.MVT_ID});rows=[]
    for prefix in ['rome','extra','ablation','compact']:
        path=Path(prefix+'_stage2_oof_predictions.parquet')
        if not path.exists():continue
        q=pd.read_parquet(path).set_index('MVT_ID').reindex(d.MVT_ID)
        for name in q:
            if not name.endswith('_sse') or name=='base_sse' or q[name].isna().any():continue
            nameblend=name[:-4]+'_blend_sse';p=.5*q[name].to_numpy()+.5*d.p_sse.to_numpy();pout[nameblend]=p
            for fold in FOLDS:
                mask=d.month.isin(fold).to_numpy();rows.extend(metric(d[mask],p[mask],nameblend,fold))
    z=pd.DataFrame(rows);z.to_csv('blend_feature_eval.csv',index=False);pout.to_parquet('blend_stage2_oof_predictions.parquet',index=False)
    s=summarize(z,pout,d);s.to_csv('blend_feature_summary.csv',index=False);print(s[s.subset.isin(['all','delayed'])].to_string(index=False),flush=True)
if __name__=='__main__':main()

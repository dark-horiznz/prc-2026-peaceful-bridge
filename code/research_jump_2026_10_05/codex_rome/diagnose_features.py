#!/usr/bin/env python3
"""Descriptive checks only. OOF residual summaries do not feed any fitted model."""
import pandas as pd,numpy as np
from pathlib import Path
from evaluate_rome_features import prepare

def main():
    x,d,base=prepare();z=d[d.g>1200].copy();bins={
    'tail_inbound_copy':z.tail_arr_arr_copy.map({0:'normal',1:'copy'}).fillna('unmatched'),
    'stand_inbound_copy':z.stand_arr_arr_copy.map({0:'normal',1:'copy'}).fillna('unmatched'),
    'local_day_difference':z.clock_day_diff.clip(-1,2).astype(str),
    'tail_available':z.ads_has_tail.astype(str),
    'scheduled_before_inbound_block':z.stand_arr_sched_before_inblock.map({0:'no',1:'yes'}).fillna('unmatched'),
    'nm_id_relative_order':pd.cut(z.id_relative_day_median,[-np.inf,-.2,-.05,.05,.2,np.inf]).astype(str) if 'id_relative_day_median' in z else pd.Series('missing',index=z.index)}
    out=[]
    for feature,b in bins.items():
        for cohort,ids in b.groupby(b).groups.items():
            v=z.loc[ids];pred=v.p_sse*v.g+(1-v.p_sse)*v.n
            out.append(dict(feature=feature,cohort=cohort,rows=len(v),copy_rate=v.cp.mean(),base_p_log=v.p_log.mean(),base_p_sse=v.p_sse.mean(),sse=((pred-v.y)**2).sum(),sse_share=((pred-v.y)**2).sum()/((z.p_sse*z.g+(1-z.p_sse)*z.n-z.y)**2).sum()))
    pd.DataFrame(out).to_csv('descriptive_cohorts.csv',index=False)
    # Timestamp-unit and plausibility checks.
    v=x.ads_prev_landing_to_take.dropna();assert v.median()>300 and v.median()<86400
    assert not x.MVT_ID.duplicated().any();assert len(x)==187603
    summary={'departures':len(x),'oof_rows':len(d),'excluded_2025':int(((x.split=='train')&~x.lbl).sum()),'rank_rows':int((x.split=='rank').sum()),'ads_prev_landing_to_take_quantiles':v.quantile([0,.25,.5,.75,1]).to_dict()}
    import json
    Path('data_checks.json').write_text(json.dumps(summary,indent=2))
    print(pd.DataFrame(out).to_string(index=False))
if __name__=='__main__':main()

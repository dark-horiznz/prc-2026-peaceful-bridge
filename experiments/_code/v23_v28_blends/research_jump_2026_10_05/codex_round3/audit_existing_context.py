#!/usr/bin/env python3
"""Read-only audit of the supplied prior-context exports, not a new feature set."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2);pa.set_io_thread_count(2)
from build_features import ALL,sec

OLD='<project_root>/research_jump_2026_10_05/codex_residuals/'
f=pd.read_parquet(OLD+'feature_table_runway_order_queue.parquet',columns=['MVT_ID','rw_group_n','rw_gap_prev','rw_cnt_pm5m','rw_cnt_pm10m','rw_cnt_pm15m','rw_cnt_pm30m'])
d=pd.read_parquet(ALL,columns=['MVT_ID','ADEP','RUNWAY','MVT_TIME_UTC'],filters=[('PHASE','==','DEP')])
d['t']=sec(d.MVT_TIME_UTC);d['day']=d.MVT_TIME_UTC.dt.date
s=d.sort_values(['ADEP','day','RUNWAY','t'],kind='stable')
s['true_gap']=s.t-s.groupby(['ADEP','day','RUNWAY'],observed=True).t.shift()
f=f.merge(s[['MVT_ID','ADEP','day','RUNWAY','t','true_gap']],on='MVT_ID',validate='one_to_one',sort=False)
mask=f.true_gap.gt(0)&f.rw_gap_prev.notna()
ratio=f.loc[mask,'rw_gap_prev'].to_numpy()/f.loc[mask,'true_gap'].to_numpy()
out={'rows':len(f),'source_timestamp_dtype':str(d.MVT_TIME_UTC.dtype),'nonzero_gap_comparisons':int(mask.sum()),'gap_scale_median':float(np.median(ratio)),'gap_scale_min':float(np.min(ratio)),'gap_scale_max':float(np.max(ratio)),'rw_window_equals_full_day_fraction':{str(w):float((f[f'rw_cnt_pm{w}m']==f.rw_group_n-1).mean()) for w in [5,10,15,30]}}
oldarr=pd.read_parquet(OLD+'feature_table_arrival_turn.parquet',columns=['arr_area_cnt_pm30m','arr_area_cnt_pm60m','arr_area_cnt_pm120m'])
out['arrival_area_window_counts_identical_fraction']=float((oldarr.arr_area_cnt_pm30m.eq(oldarr.arr_area_cnt_pm60m)&oldarr.arr_area_cnt_pm30m.eq(oldarr.arr_area_cnt_pm120m)).mean())
samples=[]
for apt in sorted(d.ADEP.dropna().unique()):
    for year in [2025,2026]:
        choices=f[(f.ADEP==apt)&(pd.to_datetime(f.day).dt.year==year)&f.true_gap.notna()]
        if len(choices)==0:continue
        row=choices.iloc[len(choices)//2]
        times=d.loc[(d.ADEP==apt)&(d.day==row.day)&(d.RUNWAY==row.RUNWAY),'t'].to_numpy()
        actual=int((np.abs(times-row.t)<=300).sum()-1)
        samples.append({'MVT_ID':int(row.MVT_ID),'airport':apt,'year':year,'runway':row.RUNWAY,'legacy_pm5_count':int(row.rw_cnt_pm5m),'true_pm5_count':actual,'legacy_gap':float(row.rw_gap_prev),'true_gap_seconds':float(row.true_gap)})
pd.DataFrame(samples).to_csv('existing_context_audit_samples.csv',index=False)
out['sample_pm5_real_min']=min(r['true_pm5_count'] for r in samples);out['sample_pm5_real_max']=max(r['true_pm5_count'] for r in samples)
out['interpretation']='Supplied prior context exports compress time by 1000. Window counts grouped within a day are full-day totals. This proves an export/cache issue; supplied F stays fixed, and corrected duplicates were not evaluated as new families. Multiplying gap features alone does not change split ordering of retrained tree models.'
assert np.allclose(ratio,.001,rtol=1e-6)
assert all(v==1 for v in out['rw_window_equals_full_day_fraction'].values())
Path('existing_context_audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2),flush=True)

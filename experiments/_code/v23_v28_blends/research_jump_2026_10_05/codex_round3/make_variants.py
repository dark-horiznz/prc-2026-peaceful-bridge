#!/usr/bin/env python3
"""Exploratory feature-family ablations; no labels or external data read."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
import pandas as pd
import pyarrow as pa
pa.set_cpu_count(2);pa.set_io_thread_count(2)
from build_features import save

variants={
 'banks_structure':('banks',lambda c:not c.endswith('late_mean')),
 'ops_airline':('ops',lambda c:c.startswith('ops_op_')),
 'queue_position':('queue',lambda c:'winter' not in c and any(c.endswith('_'+key) for key in ['b_n','t_n','remaining_before_me','cleared_ahead','arrived_during','net_growth'])),
}
for name,(source,select) in variants.items():
    f=pd.read_parquet(f'candidate_{source}.parquet')
    cols=[c for c in f.columns if c!='MVT_ID' and select(c)]
    save(f[['MVT_ID']],{c:f[c].to_numpy() for c in cols},name)

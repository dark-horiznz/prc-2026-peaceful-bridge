"""Fixed local inputs and experiment settings. No network operations."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='4'
from pathlib import Path
import pyarrow as pa
pa.set_cpu_count(4)
pa.set_io_thread_count(1)
ROOT=Path(__file__).resolve().parent
ALL='<scratch>'
POST='<scratch>'
VAL=POST+'/val_fkra.parquet'
RANK=POST+'/rank_fkra.parquet'
WEATHER=Path('<project_root>/research_below200/round2/weather')
PAIRS=['1-7','2-8','3-9','4-10','5-11','6-12']
PARAMS=dict(objective='regression',n_estimators=320,learning_rate=.035,num_leaves=15,max_depth=5,
            min_child_samples=500,subsample=.85,subsample_freq=1,colsample_bytree=.85,
            reg_alpha=1.,reg_lambda=30.,max_bin=63,n_jobs=4,verbosity=-1,force_col_wise=True)
def sec(s):
    import numpy as np
    a=s.to_numpy(dtype='datetime64[ns]').astype('int64').astype('float64')/1e9
    a[s.isna().to_numpy()]=np.nan
    return a

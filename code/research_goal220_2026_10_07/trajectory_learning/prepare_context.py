"""Persist the existing feature control in compact numeric arrays, without targets."""
import os
for task_env in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[task_env]='2'
from pathlib import Path
import numpy as np,pandas as pd,pyarrow.parquet as pq,json,gc,time
HERE=Path(__file__).resolve().parent
SOURCE=Path('<scratch>')

def main():
    meta=json.loads(Path(str(SOURCE)+'.json').read_text())
    matches=pd.read_parquet(HERE/'matches_train.parquet',columns=['MVT_ID'])
    ids=pq.read_table(SOURCE,columns=['MVT_ID'],use_threads=False).column('MVT_ID').to_numpy()
    loc=pd.Index(ids).get_indexer(matches.MVT_ID);assert np.all(loc>=0)
    nums=meta['NUMS'];cats=meta['CATS'];columns=nums+cats
    out=np.lib.format.open_memmap(HERE/'context_train.npy',mode='w+',dtype='float32',shape=(len(matches),len(columns)))
    category_levels={}
    for start in range(0,len(nums),16):
        cols=nums[start:start+16]
        t=pq.read_table(SOURCE,columns=cols,use_threads=False)
        for j,c in enumerate(cols):out[:,start+j]=t[c].to_numpy()[loc]
        del t;gc.collect();print('NUMERIC',start+len(cols),'/',len(nums),flush=True)
    for j,c in enumerate(cats):
        v=pq.read_table(SOURCE,columns=[c],use_threads=False).to_pandas()[c].astype('category')
        levels=v.cat.categories.astype(str).tolist();category_levels[c]=levels
        out[:,len(nums)+j]=v.cat.codes.to_numpy()[loc]+1
        del v;gc.collect();print('CATEGORY',c,len(levels),flush=True)
    out.flush()
    record={'source':str(SOURCE),'columns':columns,'numeric':nums,'categorical':cats,'category_levels':category_levels,'shape':list(out.shape),'all_current_features_retained':len(columns)==len(meta['FEATS']),'departure_target_columns_read':False}
    (HERE/'context_meta.json').write_text(json.dumps(record,indent=2))

if __name__=='__main__':main()

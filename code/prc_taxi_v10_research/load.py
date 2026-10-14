import pandas as pd, numpy as np, glob, os
S = os.environ.get("PRC_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "prc2026_work"))  # expects $PRC_ROOT/data (unzipped) and $PRC_ROOT/work
def load_all():
    p=f"{S}/work/all.parquet"
    if os.path.exists(p): return pd.read_parquet(p)
    fs=sorted(glob.glob(f"{S}/data/training_*.parquet"))
    tr=pd.concat([pd.read_parquet(f) for f in fs],ignore_index=True); tr['split']='train'
    rk=pd.read_parquet(f"{S}/data/ranking.parquet"); rk['split']='rank'
    df=pd.concat([tr,rk],ignore_index=True)
    df.columns=[c.replace('_mvt','').replace('_flt','_f') if c.endswith('_mvt') else c.replace('_flt','_f') for c in df.columns]
    df['MVT_ID']=df['MVT_ID'].astype('int64')
    for c in df.columns:
        if str(df[c].dtype).startswith('datetime'):
            df[c]=df[c].dt.tz_localize(None)
    for c in df.select_dtypes('object').columns:
        df[c]=df[c].astype('category')
    df.to_parquet(p)
    return df
if __name__=="__main__":
    df=load_all(); print(df.shape); print(df.dtypes)

import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_columns',50)
A=pd.read_parquet("<scratch>")
A['apt']=np.where(A.PHASE=='DEP',A.ADEP.astype(str),A.ADES.astype(str))
dep=A[(A.PHASE=='DEP')&(A.split=='train')].copy()
dep['D']=(dep.MVT_TIME_UTC-dep.SCHED_TIME_UTC).dt.total_seconds()
dep['y']=dep.TAXITIME_SEC
big=dep[(dep.y>7200)].copy()
print("train rows with y>7200:",len(big)," by class:")
big['cls']=np.select([(big.y-big.D).abs()<=10,(big.y>80000)],['echo','>80000'],'other')
print(big.groupby(['apt','cls']).size().unstack(fill_value=0).to_string())
oth=big[(big.cls=='other')&(big.y>20000)].sort_values('y',ascending=False)
cols=['MVT_ID','apt','FLIGHT','MVT_TIME_UTC','BLOCK_TIME_UTC','SCHED_TIME_UTC','LOBT_f','AOBT_3_f','EOBT_1_f','y','D','STAND','RUNWAY']
print("\nlargest 'other' (not echo, not >80000) rows y>20000:")
print(oth[cols].head(25).to_string(index=False))
# relation y vs D for those
oth=oth.assign(y_minus_D=oth.y-oth.D, y_minus_86400=oth.y-86400, D_minus_86400=oth.D-86400)
print(oth[['apt','y','D','y_minus_D','y_minus_86400','D_minus_86400']].head(25).to_string(index=False))
print("\nrows y>80000 (all):")
b2=big[big.y>80000].sort_values('y',ascending=False)
b2=b2.assign(y_minus_86400=b2.y-86400, D_minus_y=b2.D-b2.y)
print(b2[['apt','FLIGHT','MVT_TIME_UTC','y','D','y_minus_86400','D_minus_y','AOBT_3_f','SCHED_TIME_UTC','BLOCK_TIME_UTC']].to_string(index=False))

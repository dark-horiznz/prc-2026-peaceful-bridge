import pandas as pd, numpy as np, json
O="<project_root>/prc_taxi_v10_research/outputs/"
v=pd.read_parquet(O+"kaggle_v11/validation_oof.parquet")
r=pd.read_parquet(O+"blend_v13/rank_components_v13.parquet")
for name,d in [("validation",v),("ranking",r)]:
    d=d.copy()
    d['gap']=(d.g_SCHED-d.n)
    d['hedge_var']=d.p*(1-d.p)*d.gap**2         # model-implied variance of the copy mixture
    d['p_gt']=d.p>0.5
    print(f"\n=== {name}: n={len(d)}")
    print(" mean p:",round(d.p.mean(),4)," rows p>0.5:",int((d.p>0.5).sum())," p>0.2:",int((d.p>0.2).sum())," p>0.05:",int((d.p>0.05).sum()))
    print(" implied hedge variance (mean over rows) = ",round(d.hedge_var.mean(),1)," -> RMSE-equivalent ",round(np.sqrt(d.hedge_var.mean()),1))
    print(" by airport (hedge var contrib to overall MSE):")
    print((d.groupby('apt').hedge_var.sum()/len(d)).round(1).to_dict())
    big=d[d.gap.abs()>3000]
    print(" rows with |g_SCHED-n|>3000s:",len(big)," ({:.2%}) ; their share of implied hedge var: {:.2f}".format(len(big)/len(d), big.hedge_var.sum()/d.hedge_var.sum()))
    print(" rule counts:",d.rule.value_counts().to_dict())
    if 'y' in d:
        d['se']=(d.y-d.pred)**2
        print(" observed MSE total:",round(d.se.mean(),1))
        # observed MSE among rows in the 'hedge' regime |gap|>3000
        print(" observed SSE share in |gap|>3000 rows:",round(d[d.gap.abs()>3000].se.sum()/d.se.sum(),3))
        print(" observed MSE contribution from |gap|>3000 rows:",round(d[d.gap.abs()>3000].se.sum()/len(d),1))
        # calibration of p in big-gap rows
        d['is_copy']=(d.y-d.g_SCHED).abs()<=10
        bg=d[d.gap.abs()>3000]
        print(" in big-gap rows: mean p",round(bg.p.mean(),3)," actual copy rate",round(bg.is_copy.mean(),3))
        print(" AUC-ish: mean p copy vs non-copy:",round(bg[bg.is_copy].p.mean(),3), round(bg[~bg.is_copy].p.mean(),3))

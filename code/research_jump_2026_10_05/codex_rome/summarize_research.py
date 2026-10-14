#!/usr/bin/env python3
"""Consolidate evaluated candidates, paired SSE and pooled AUC. No training."""
from pathlib import Path
import json,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from evaluate_rome_features import prepare

def main():
    _,d,_=prepare();detail=[];prob=pd.DataFrame({'MVT_ID':d.MVT_ID})
    for prefix in ['rome','extra','ablation','compact','blend']:
        path=Path(prefix+'_feature_eval.csv');pr=Path(prefix+'_stage2_oof_predictions.parquet')
        if not path.exists():continue
        z=pd.read_csv(path);z['run']=prefix;detail.append(z)
        p=pd.read_parquet(pr);cols=[c for c in p if c!='MVT_ID' and c not in prob]
        prob=prob.merge(p[['MVT_ID']+cols],on='MVT_ID',validate='one_to_one')
    det=pd.concat(detail,ignore_index=True).drop_duplicates(['model','fold','subset'],keep='first')
    counts=det.groupby(['model','subset']).fold.nunique();good=counts[counts==6].index
    det=det.set_index(['model','subset']).loc[good].reset_index();det.to_csv('all_candidate_fold_metrics.csv',index=False)
    rows=[];g=d.g.to_numpy();n=d.n.to_numpy();y=d.y.to_numpy();baseline=(d.p_sse.to_numpy()*g+(1-d.p_sse.to_numpy())*n-y)**2
    q=prob.set_index('MVT_ID').reindex(d.MVT_ID)
    for model,z in det.groupby('model'):
        p=d[model].to_numpy() if model in ['p_log','p_sse'] else q[model].to_numpy()
        assert np.isfinite(p).all();err=(p*g+(1-p)*n-y)**2
        for sub,mask in [('all',np.ones(len(d),bool)),('delayed',g>1200)]:
            v=z[z.subset==sub];sse=err[mask].sum();b=baseline[mask].sum()
            rows.append(dict(model=model,run=v.run.iloc[0],subset=sub,rows=int(mask.sum()),mean_fold_auc=v.auc.mean(),pooled_auc=roc_auc_score(d.cp[mask],p[mask]),sse=sse,rmse=np.sqrt(sse/mask.sum()),gain_pct=100*(1-sse/b),fold_wins=int((v.sse<v.base_sse-1e-3).sum())))
    s=pd.DataFrame(rows);s.to_csv('all_candidate_summary.csv',index=False)
    piv=s.pivot(index='model',columns='subset',values='gain_pct')
    primary=s[(s.subset=='all')&s.model.str.endswith('_sse')&~s.model.isin(['base_sse','p_sse'])].sort_values('gain_pct',ascending=False)
    best=primary.iloc[0];print(primary.to_string(index=False));qualified=primary[(primary.gain_pct>2)&(primary.fold_wins>=4)].copy()
    if len(qualified):print('QUALIFIED',qualified.to_string(index=False))
    else:print('NO QUALIFYING CANDIDATE')
    # Calendar-week paired block bootstrap; descriptive after model selection.
    blocks=d.MVT_TIME_UTC.dt.to_period('W').astype(str)
    selected=primary.head(4).model.tolist();ci=[];rng=np.random.default_rng(20261005)
    for model in selected:
        p=q[model].to_numpy();err=(p*g+(1-p)*n-y)**2
        for sub,mask in [('all',np.ones(len(d),bool)),('delayed',g>1200)]:
            tab=pd.DataFrame({'block':blocks[mask],'base':baseline[mask],'new':err[mask]}).groupby('block').sum()
            draws=rng.integers(0,len(tab),size=(4000,len(tab)))
            gains=100*(1-tab.new.to_numpy()[draws].sum(axis=1)/tab.base.to_numpy()[draws].sum(axis=1))
            ci.append({'model':model,'subset':sub,'week_blocks':len(tab),'lo_pct':float(np.quantile(gains,.025)),'hi_pct':float(np.quantile(gains,.975))})
    pd.DataFrame(ci).to_csv('paired_week_bootstrap.csv',index=False)
    maxdiff=max(abs(q.base_sse.to_numpy()-d.p_sse.to_numpy()))
    Path('final_validation.json').write_text(json.dumps({'scoring_rows':len(d),'delayed_rows':int((g>1200).sum()),'baseline_reproduction_max_p_error':float(maxdiff),'qualified_models':qualified[['model','run','gain_pct','fold_wins']].to_dict('records'),'best_model':best.model,'best_gain_pct':float(best.gain_pct),'tested_feature_sets':int((s.subset.eq('all')&s.model.str.endswith('_sse')&~s.model.isin(['base_sse','p_sse'])).sum()),'all_output_under_cwd':True,'network_used':False},indent=2))
if __name__=='__main__':main()

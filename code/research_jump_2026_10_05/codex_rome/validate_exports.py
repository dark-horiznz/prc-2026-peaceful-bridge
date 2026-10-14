#!/usr/bin/env python3
"""Independent artifact QA: universe, feature values, OOF identity and metric parity."""
from pathlib import Path
import json,numpy as np,pandas as pd
from evaluate_rome_features import prepare

def main():
    x,d,_=prepare();raw=x.set_index('MVT_ID');benchmark=d.set_index('MVT_ID');checks=[]
    for filename,model in [('rome_validated_new_features.parquet','fallback_nm_gated_sse'),('rome_stand_new_features.parquet','fallback_stand_only_sse')]:
        p=pd.read_parquet(filename);assert len(p)==len(x) and not p.MVT_ID.duplicated().any();assert set(p.MVT_ID)==set(x.MVT_ID)
        assert not set(['cp','y','BLOCK_TIME_UTC','TAXITIME_SEC']).intersection(p.columns)
        assert p[['p_log_new','p_sse_new','p_new']].notna().all().all();assert p.p_new.between(0,1).all()
        q=p.set_index('MVT_ID');v=q.reindex(benchmark.index);o=pd.read_parquet('compact_stage2_oof_predictions.parquet').set_index('MVT_ID').reindex(benchmark.index)
        pdiff=float(np.max(abs(v.p_new-o[model])));assert pdiff<1e-14
        for c in p.columns:
            if c.startswith('nm_gate_'):
                original=c.removeprefix('nm_gate_');expected=raw[original].where(raw.nm.eq(0)).reindex(q.index)
                np.testing.assert_allclose(q[c],expected,equal_nan=True)
            elif c.startswith('fallback_stand_arr_'):
                np.testing.assert_allclose(q[c],raw[c].reindex(q.index),equal_nan=True)
        assert q.loc[x.loc[x.split.eq('rank'),'MVT_ID'],'probability_source'].eq('fullfit_2025').all()
        assert q.loc[x.loc[x.split.eq('train'),'MVT_ID'],'probability_source'].eq('oof_month_pair').all()
        err=(v.p_new*benchmark.g+(1-v.p_new)*benchmark.n-benchmark.y)**2
        summary=pd.read_csv('all_candidate_summary.csv');s=summary[(summary.model==model)&summary.subset.eq('all')].iloc[0];assert abs(err.sum()-s.sse)<1e-3
        if 'p_new_blend' in q:
            np.testing.assert_allclose(q.p_new_blend,.5*q.p_sse_new+.5*q.p_sse_baseline,rtol=0,atol=1e-15)
            blend=pd.read_parquet('blend_stage2_oof_predictions.parquet').set_index('MVT_ID').reindex(benchmark.index)
            np.testing.assert_allclose(v.p_new_blend,blend.fallback_nm_gated_blend_sse,rtol=0,atol=1e-15)
        checks.append({'file':filename,'model':model,'rows':len(p),'train_rows':int(p.split.eq('train').sum()),'rank_rows':int(p.split.eq('rank').sum()),'oof_max_probability_difference':pdiff,'sse_from_export':float(err.sum()),'no_departure_labels':True,'all_checks_passed':True})
    Path('export_validation.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
    primary=pd.read_parquet('rome_validated_new_features.parquet');primary[primary.split.eq('rank')].groupby('fold').p_new.describe().to_csv('rank_probability_distribution.csv')
    # Full-fit distribution by actual test month and NM presence (no labels).
    z=x[['MVT_ID','nm','MVT_TIME_UTC']].merge(primary[['MVT_ID','p_new','p_new_blend','split']],on='MVT_ID',validate='one_to_one');z=z[z.split.eq('rank')]
    dist=z.groupby([z.MVT_TIME_UTC.dt.month,z.nm]).agg(rows=('MVT_ID','size'),mean_p=('p_new','mean'),mean_blend=('p_new_blend','mean'));dist.to_csv('rank_probability_by_month_nm.csv');print(dist.to_string())
if __name__=='__main__':main()

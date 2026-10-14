"""Validate ID alignment, label isolation, allowed arrival covariates and sets."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,resource
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train_attention import BatchStore,AttentionStacker,InteractionStacker
ROOT=Path(__file__).resolve().parent

def main():
    torch.set_num_threads(1)
    s=BatchStore();info=s.info
    rng=np.random.default_rng(1006)
    rows=rng.choice(len(s.meta),size=10000,replace=False)
    idx=s.idx[rows];nei=s.nei[rows];valid=nei>=0;safe=np.maximum(nei,0)
    assert np.isfinite(s.num).all()
    assert (s.num[s.idx,20]==1).all()
    assert (s.num[s.idx,16]==0).all() and (s.num[s.idx,17]==1).all()
    assert (s.cat[safe,0][valid]==np.broadcast_to(s.cat[idx,0,None],nei.shape)[valid]).all()
    assert (np.abs(s.t[safe]-s.t[idx,None])[valid]<=3600).all()
    assert not (nei==idx[:,None]).any()
    for row in nei:
        a=row[row>=0];assert len(a)==len(np.unique(a))
    rr=rows[:32]
    args=s.batch(rr,torch.device('cpu'))
    old=s.target.copy();s.target[:]=np.nan
    poisoned=s.batch(rr,torch.device('cpu'))
    assert all(torch.equal(a,b) for a,b in zip(args,poisoned))
    s.target=old
    torch.manual_seed(1006);model=AttentionStacker(info).eval()
    with torch.no_grad():
        # Nonzero random output weights make invariance check substantive.
        torch.nn.init.normal_(model.context_head[-1].weight,std=.2)
        a=model(*args)
        perm=torch.randperm(args[2].shape[1])
        b=model(args[0],args[1],*[v[:,perm] for v in args[2:]])
        err=float(torch.max(torch.abs(a-b)))
        assert err<1e-5
    meta=s.meta.iloc[:s.n]
    e=pd.read_parquet('<scratch>')
    assert np.array_equal(meta.MVT_ID,e.MVT_ID)
    assert np.array_equal(meta.fold,e.fold)
    assert np.allclose(meta.E,e.final,rtol=1e-6,atol=1e-3)
    assert np.array_equal(meta.y,e.y)
    checks={'train_rows':s.n,'rank_rows':len(s.meta)-s.n,'matched_unique_ids':not s.meta.MVT_ID.duplicated().any(),
            'all_feature_values_finite':True,'sample_neighborhoods_same_airport_no_self_unique_within_60min':True,
            'departure_block_and_taxi_not_in_tensors':True,'target_poisoning_does_not_change_any_batch_input':True,
            'set_permutation_max_error':err,'E_alignment_and_labels_match':True,
            'audit_peak_rss_gb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9}
    if (ROOT/'cache/neighbors_ground.npy').exists():
        g=BatchStore('neighbors_ground.npy');ne=g.nei[rows];ok=ne>=0;safe=np.maximum(ne,0)
        assert (g.cat[safe,0][ok]==np.broadcast_to(g.cat[g.idx[rows],0,None],ne.shape)[ok]).all()
        assert (np.abs(g.t[safe]-g.t[g.idx[rows],None])[ok]<=3600).all()
        assert not (ne==g.idx[rows,None]).any()
        for row in ne:
            nz=row[row>=0];assert len(nz)==len(np.unique(nz))
        ar=g.batch(rows[:16],torch.device('cpu'));im=InteractionStacker(info).eval()
        with torch.no_grad():
            torch.nn.init.normal_(im.context_head[-1].weight,std=.2)
            p=im(*ar);perm=torch.randperm(ar[2].shape[1])
            pp=im(ar[0],ar[1],*[v[:,perm] for v in ar[2:]])
            diff=float(torch.max(torch.abs(p-pp)));assert diff<1e-5
        checks.update(ground_neighbors_checks_passed=True,interaction_permutation_max_error=diff)
    (ROOT/'results/validation.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2),flush=True)

if __name__=='__main__': main()

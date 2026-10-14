#!/usr/bin/env python3
"""Compare added features to matched no-new-feature fits under two fresh seeds."""
import argparse,time,pandas as pd,numpy as np
from evaluate_rome_features import prepare,fold_data,departure_handler_features,normal_train,fit_pair,sets,FOLDS,add_nm_gates

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--set',required=True);args=ap.parse_args();_,d,base=prepare();rows=[];start=time.time()
    for fold in FOLDS:
        months=[m for m in range(1,13) if m not in fold];dd,new=fold_data(d,months)
        if args.set=='fallback_nm_gated':dd=add_nm_gates(dd)
        if args.set in ['dep_handler_peers','expanded_all']:dd=pd.concat([dd,departure_handler_features(dd,months)],axis=1)
        tr=dd[dd.month.isin(months)];te=dd[dd.month.isin(fold)];c0=base+[p+'_'+c for p in ['f','o'] for c in ['nmrate','cprate','n','delayed']];c1=list(dict.fromkeys(c0+sets(dd)[args.set]));ntr=normal_train(tr,c0,months,'_'.join(map(str,fold)))
        for seed in [23,57]:
            _,pb,_,_=fit_pair(tr,te,c0,ntr,seed);_,pn,_,_=fit_pair(tr,te,c1,ntr,seed)
            for sub,mask in [('all',np.ones(len(te),bool)),('delayed',te.g.to_numpy()>1200)]:
                g=te.g.to_numpy()[mask];n=te.n.to_numpy()[mask];y=te.y.to_numpy()[mask]
                b=((pb[mask]*g+(1-pb[mask])*n-y)**2).sum();z=((pn[mask]*g+(1-pn[mask])*n-y)**2).sum()
                rows.append({'set':args.set,'fold':str(fold),'seed':seed,'subset':sub,'rows':int(mask.sum()),'base_sse':b,'new_sse':z,'gain_pct':100*(1-z/b)})
            pd.DataFrame(rows).to_csv('seed_sensitivity.csv',index=False)
            print('fold',fold,'seed',seed,'all gain',rows[-2]['gain_pct'],'elapsed',int(time.time()-start),flush=True)
    q=pd.DataFrame(rows);s=q.groupby(['seed','subset']).agg(base_sse=('base_sse','sum'),new_sse=('new_sse','sum'),fold_wins=('gain_pct',lambda v:int((v>0).sum())));s['gain_pct']=100*(1-s.new_sse/s.base_sse);s.to_csv('seed_sensitivity_summary.csv');print(s.to_string(),flush=True)
if __name__=='__main__':main()

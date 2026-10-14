"""Conditional set attention for clipped E residuals; CPU/MPS supported.

No other departure labels enter a training or prediction batch. Neighbors
may belong to held-out months because their movements and E predictions
are known covariates. Only the selected fold's training targets enter loss.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import argparse,json,time,gc,resource
import numpy as np
import pandas as pd
import torch
from torch import nn
from evaluate import evaluate
ROOT=Path(__file__).resolve().parent

class BatchStore:
    def __init__(self,neighbor_file='neighbors.npy'):
        self.info=json.loads((ROOT/'cache/info.json').read_text())
        self.meta=pd.read_parquet(ROOT/'cache/meta.parquet')
        self.num=np.load(ROOT/'cache/movement_num.npy',mmap_mode='r')
        self.cat=np.load(ROOT/'cache/movement_cat.npy',mmap_mode='r')
        self.idx=np.load(ROOT/'cache/target_idx.npy',mmap_mode='r')
        self.neighbor_file=neighbor_file
        self.nei=np.load(ROOT/'cache'/neighbor_file,mmap_mode='r')
        self.t=np.load(ROOT/'cache/movement_time.npy',mmap_mode='r')
        self.target=np.clip(self.meta.y.to_numpy()-self.meta.E.to_numpy(),-1800,1800).astype(np.float32)/600
        self.n=self.info['n_train']
        self.rel_dim=18
    def batch(self,rows,device,neighbors=True):
        ownidx=self.idx[rows]
        on=self.num[ownidx].copy();oc=self.cat[ownidx].astype(np.int64)
        on[:,0]=np.clip(on[:,0],-8,8)
        if not neighbors:
            return tuple(torch.from_numpy(a).to(device) for a in [on,oc])
        ni=self.nei[rows];mask=ni>=0;safe=np.maximum(ni,0)
        nnum=self.num[safe].copy();ncat=self.cat[safe].astype(np.int64)
        nnum[:,:,0]=np.clip(nnum[:,:,0],-8,8)
        dt=(self.t[safe]-self.t[ownidx,None]).astype(np.float32)/3600
        isdep=nnum[:,:,20]>.5
        # Movement columns: E, seven time offsets, arrival taxi-in, hour/phase.
        # Departure inferred block is movement-E; arrival block is movement+taxi-in.
        blockrel=dt+np.where(isdep,-nnum[:,:,0]/2,nnum[:,:,16]/2)
        ownblockrel=blockrel+on[:,0,None]/2
        rel=[dt,np.abs(dt),(dt<0).astype(np.float32),
             (ncat[:,:,1]==oc[:,None,1]).astype(np.float32),
             (ncat[:,:,2]==oc[:,None,2]).astype(np.float32),
             (ncat[:,:,4]==oc[:,None,4]).astype(np.float32),
             (ncat[:,:,3]==oc[:,None,3]).astype(np.float32),
             blockrel,ownblockrel,isdep.astype(np.float32)]
        for col in [2,4,6,10]: # schedule, LOBT, IOBT, AOBT_3
            orderrel=dt+nnum[:,:,col]-on[:,None,col]
            present=(nnum[:,:,col+1]<.5)&(on[:,None,col+1]<.5)&isdep
            rel.extend([np.where(present,orderrel,0),((dt*orderrel<0)&present).astype(np.float32)])
        rel=np.clip(np.stack(rel,axis=-1),-8,8).astype(np.float32)
        assert rel.shape[-1]==self.rel_dim
        # All-masked sets have a dummy zero token, avoiding undefined softmax.
        nnum[~mask]=0;ncat[~mask]=0;rel[~mask]=0
        arrays=[on,oc,nnum,ncat,rel,mask]
        return tuple(torch.from_numpy(a).to(device) for a in arrays)

class AttentionStacker(nn.Module):
    def __init__(self,info,neighbors=True,width=32):
        super().__init__();self.neighbors=neighbors;self.width=width
        self.emb=nn.ModuleList([nn.Embedding(n,4,padding_idx=0) for n in info['vocab_sizes']])
        inp=len(info['num_names'])+4*len(self.emb)
        self.own=nn.Sequential(nn.Linear(inp,64),nn.SiLU(),nn.Linear(64,width),nn.SiLU())
        self.own_head=nn.Sequential(nn.Linear(width,32),nn.SiLU(),nn.Linear(32,1))
        nn.init.zeros_(self.own_head[-1].weight);nn.init.zeros_(self.own_head[-1].bias)
        if neighbors:
            self.token=nn.Sequential(nn.Linear(inp+18,48),nn.SiLU(),nn.Linear(48,width),nn.SiLU())
            self.query=nn.Linear(width,width)
            self.key=nn.Linear(width,width)
            self.value=nn.Linear(width,width)
            self.rel_bias=nn.Linear(18,4,bias=False)
            self.context_head=nn.Sequential(nn.Linear(width*3,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
            nn.init.zeros_(self.context_head[-1].weight);nn.init.zeros_(self.context_head[-1].bias)
    def encode(self,n,c):
        return torch.cat([n]+[emb(c[...,j]) for j,emb in enumerate(self.emb)],dim=-1)
    def contextualize(self,z,own,mask):
        return z,own
    def forward(self,on,oc,nnm=None,nc=None,rel=None,mask=None):
        own=self.own(self.encode(on,oc))
        pred=self.own_head(own).squeeze(-1)
        if not self.neighbors: return pred
        z=self.token(torch.cat([self.encode(nnm,nc),rel],dim=-1))
        z,own=self.contextualize(z,own,mask)
        b,k,d=z.shape;hd=d//4
        q=self.query(own).reshape(b,4,hd)
        key=self.key(z).reshape(b,k,4,hd)
        score=(q[:,None]*key).sum(-1)/(hd**.5)+self.rel_bias(rel)
        # Softmax in zero-neighbor rows is zeroed afterwards.
        score=score.masked_fill(~mask[...,None],-1e4)
        attn=torch.softmax(score,dim=1)*mask[...,None]
        value=self.value(z).reshape(b,k,4,hd)
        pooled=(attn[...,None]*value).sum(1).reshape(b,d)
        mean=(z*mask[...,None]).sum(1)/mask.sum(1).clamp_min(1)[:,None]
        return pred+self.context_head(torch.cat([own,pooled,mean],dim=-1)).squeeze(-1)

class InteractionStacker(AttentionStacker):
    """Two token-to-token attention blocks learn relations among neighbors."""
    def __init__(self,info,width=32):
        super().__init__(info,True,width)
        layer=nn.TransformerEncoderLayer(d_model=width,nhead=4,dim_feedforward=64,
            dropout=.05,activation='gelu',batch_first=True,norm_first=True)
        self.interactions=nn.TransformerEncoder(layer,num_layers=2,enable_nested_tensor=False)
    def contextualize(self,z,own,mask):
        tokens=torch.cat([own[:,None],z],dim=1)
        pad=torch.cat([torch.zeros((len(own),1),dtype=torch.bool,device=own.device),~mask],dim=1)
        out=self.interactions(tokens,src_key_padding_mask=pad)
        return out[:,1:],out[:,0]

def make_model(info,kind):
    if kind=='interaction_nn':return InteractionStacker(info)
    return AttentionStacker(info,kind!='own_nn')

def predict(model,store,rows,device,batch=4096,zero_neighbors=False):
    model.eval();out=np.empty(len(rows),dtype=np.float32)
    with torch.no_grad():
        for st in range(0,len(rows),batch):
            args=store.batch(rows[st:st+batch],device,model.neighbors)
            if zero_neighbors and model.neighbors:
                args=list(args);args[-1]=torch.zeros_like(args[-1])
            out[st:st+batch]=np.clip(model(*args).cpu().numpy()*600,-1800,1800)
    return out

def fit(model,store,rows,device,epochs=3,batch=1024,seed=1006,max_steps=None):
    rng=np.random.default_rng(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0005)
    losses=[];steps=0;start=time.monotonic()
    total_steps=epochs*((len(rows)+batch-1)//batch)
    for epoch in range(epochs):
        model.train();order=rng.permutation(rows);total=0;count=0
        for st in range(0,len(order),batch):
            rr=order[st:st+batch]
            frac=steps/max(total_steps,1)
            lr=.001*(.2+.8*(1+np.cos(np.pi*frac))/2)
            for g in opt.param_groups:g['lr']=lr
            args=store.batch(rr,device,model.neighbors)
            target=torch.from_numpy(store.target[rr]).to(device)
            opt.zero_grad(set_to_none=True)
            yp=model(*args)
            loss=torch.mean((yp-target)**2)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5)
            opt.step();total+=loss.item()*len(rr);count+=len(rr);steps+=1
            if steps%200==0:
                print(f'epoch={epoch+1} steps={steps} sec={time.monotonic()-start:.1f} train_mse_sec={total/count*360000:.1f}',flush=True)
            if max_steps and steps>=max_steps:
                print(f'BENCHMARK steps={steps} seconds={time.monotonic()-start:.3f} rows={count} loss={total/count*360000:.1f}',flush=True)
                return losses
        losses.append(total/count*360000)
        print(f'finished epoch={epoch+1} sec={time.monotonic()-start:.1f} train_mse_sec={losses[-1]:.1f}',flush=True)
    return losses

def run(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    torch.manual_seed(20261006)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('device',device,'threads',args.threads,flush=True)
    neighbor_file='neighbors_ground.npy' if args.kind=='interaction_nn' else 'neighbors.npy'
    store=BatchStore(neighbor_file);folds=store.meta.fold.to_numpy()[:store.n]
    neighbors=args.kind!='own_nn'
    if args.benchmark:
        model=make_model(store.info,args.kind).to(device)
        fit(model,store,np.flatnonzero(folds!='1-7'),device,args.epochs,args.batch,max_steps=args.benchmark)
        start=time.monotonic();p=predict(model,store,np.flatnonzero(folds=='1-7')[:10000],device)
        print('prediction10k_seconds',time.monotonic()-start,'corrstd',p.std(),flush=True)
        return
    corr=np.full(store.n,np.nan,dtype=np.float32)
    zero=np.full(store.n,np.nan,dtype=np.float32)
    for f in args.folds:
        start=time.monotonic();tr=np.flatnonzero(folds!=f);va=np.flatnonzero(folds==f)
        torch.manual_seed(20261006)
        model=make_model(store.info,args.kind).to(device)
        losses=fit(model,store,tr,device,args.epochs,args.batch)
        corr[va]=predict(model,store,va,device)
        if neighbors: zero[va]=predict(model,store,va,device,zero_neighbors=True)
        torch.save({'state_dict':model.state_dict(),'neighbors':neighbors,'neighbor_file':neighbor_file,'info':store.info,'epochs':args.epochs,'train_loss':losses},ROOT/'models'/f'{args.kind}_{f}.pt')
        out=store.meta.iloc[:store.n][['MVT_ID','fold']].copy();out[args.kind]=corr
        if neighbors:out[args.kind+'_masked']=zero
        out.to_parquet(ROOT/'results'/f'{args.kind}_oof.parquet',index=False)
        print(f'completed {args.kind} fold={f} sec={time.monotonic()-start:.1f} peak_rss_gb={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.3f}',flush=True)
        del model;gc.collect()
    if np.isfinite(corr).all():
        cs={args.kind:corr}
        if neighbors:cs[args.kind+'_masked']=zero
        evaluate(cs,args.kind)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',default='attention',choices=['attention','own_nn','interaction_nn']);p.add_argument('--threads',type=int,default=3);p.add_argument('--epochs',type=int,default=6);p.add_argument('--batch',type=int,default=1024);p.add_argument('--benchmark',type=int,default=0);p.add_argument('--folds',nargs='+',default=['1-7','2-8','3-9','4-10','5-11','6-12']);a=p.parse_args();run(a)

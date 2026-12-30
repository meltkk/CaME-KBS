"""Model training, full-catalog ranking with exact top-20 compression and paired ablations."""
from pathlib import Path
import argparse, json, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT=Path('runs/benchmark')
DEV='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
torch.set_float32_matmul_precision('high')

def tensor(x):
    return torch.as_tensor(x,device=DEV)

def mlp(i,h=48):
    return nn.Sequential(nn.Linear(i,h),nn.SiLU(),nn.Linear(h,24),nn.SiLU(),nn.Linear(24,1))

def standardize(x,n):
    v,m=torch.var_mean(x[:n].float(),dim=0,unbiased=False)
    return ((x.float()-m)/v.sqrt().clamp_min(.08)).clamp(-6,6)

class Personal(nn.Module):
    """A context-controlled, candidate-specific return model. No POI or user ID parameters."""
    def __init__(self):
        super().__init__()
        self.context=nn.Linear(16,64)
        self.proj=nn.Linear(40,64)
        self.out=nn.Sequential(nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,g,x):
        return self.out(self.proj(x)+self.context(g)[:,None]).squeeze(-1)

class Explorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust=mlp(24)
    def forward(self,x,b,tail):
        return torch.cat([self.adjust(x).squeeze(-1)+b,tail[:,0:1]],1)

def groups(rank,freq,rep):
    masks={'all':np.ones_like(freq,bool),'tail':freq<=1,'unseen':freq==0,
           'return':rep>=0,'novel':rep<0,'unseen_novel':(freq==0)&(rep<0)}
    result={}
    for name,mask in masks.items():
        r=rank[mask]
        v={'n':int(len(r))}
        for k in (1,10,20):
            v['HR@'+str(k)]=float(np.mean(r<=k))
            if k>1:v['NDCG@'+str(k)]=float(np.mean((r<=k)/np.log2(1.+r)))
        result[name]=v
    return result

def fit_aux(out,seed,G,repeat,split,y):
    """Factorized likelihood. The two components are independent of the return scorer."""
    file=out/f'aux_{seed}.npz'
    tr,va,te=[np.flatnonzero(split==n) for n in range(3)]
    torch.manual_seed(seed)
    gate=mlp(16,32).to(DEV)
    truth=tensor((repeat>=0).astype('f'))
    opt=torch.optim.AdamW(gate.parameters(),lr=.005,weight_decay=.001)
    train=tensor(tr)
    for _ in range(8):
        for i in train[torch.randperm(len(train),device=DEV)].split(2048):
            loss=F.binary_cross_entropy_with_logits(gate(G[i]).flatten(),truth[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    logit=gate(G[len(tr):]).detach()
    with np.load(out/'explore.npz') as f:
        rows=f['rows']
        head=f['head']
        tail=tensor(f['tail'])
        X=tensor(f['X'])
    n=int(sum(split[rows]==0))
    assert np.array_equal(rows[n:],np.r_[va,te])
    base=X[:,:,0].float()
    X=standardize(X.view(-1,24),n*head.shape[1]).view(len(rows),-1,24)
    idx=np.concatenate([head[n:],tail[n:,21:].cpu().numpy().astype('i')],1)
    # Labels only affect the training objective, never the candidate list.
    hit=(head[:n]==y[rows[:n],None])
    label=tensor(np.where(hit.any(1),hit.argmax(1),head.shape[1]))
    net=Explorer().to(DEV)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.001)
    for _ in range(7):
        for i in torch.randperm(n,device=DEV).split(1024):
            loss=F.cross_entropy(net(X[i],base[i],tail[i]),label[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        z=torch.cat([net(X[i],base[i],tail[i]) for i in torch.arange(n,len(rows),device=DEV).split(1024)])
        scores=torch.cat([z[:,:-1],tail[n:,1:21]],1)-z.logsumexp(1,keepdim=True)
    assert torch.isfinite(scores).all() and scores.exp().sum(1).max()<=1.0001
    np.savez(file,scores=scores.cpu().numpy(),idx=idx,gate=logit.cpu().numpy())
    torch.save({'gate':gate.state_dict(),'explore':net.state_dict()},out/f'aux_{seed}.pt')
    return scores,tensor(idx),logit

def run(city,args):
    start=time.time()
    out=OUT/city
    with np.load(out/'data.npz') as f:
        q,p,u,s,off,ids,rep,freq,g=[f[k] for k in 'q p u s off ids repeat freq G'.split()]
    split=s[q]
    y=p[q]
    train,val,test=[np.flatnonzero(split==k) for k in range(3)]
    nt=len(train)
    G=standardize(tensor(g),nt)
    print(city,DEV,len(q),flush=True)
    aux={seed:fit_aux(out,seed,G,rep,split,y) for seed in args.seeds}
    print(city,'explorer ready',round(time.time()-start,1),flush=True)
    X=tensor(np.load(out/'mem.npy'))
    # Use only training rows for the normalization, shared by all model variants.
    sample=X[:off[nt]:max(1,off[nt]//250000)].float()
    v,m=torch.var_mean(sample,dim=0,unbiased=False)
    for chunks in X.split(200000):
        chunks.copy_(((chunks.float()-m)/v.sqrt().clamp_min(.08)).clamp(-6,6))
    L=np.diff(off)
    lens=tensor(L)
    first=tensor(off[:-1])
    label=tensor(rep)
    def bins(rows):
        return [(width,tensor(rows[(L[rows]>lo)&(L[rows]<=width)]))
                for lo,width in [(0,16),(16,32),(32,64),(64,96),(96,160),(160,256),(256,384),(384,640)]
                if ((L[rows]>lo)&(L[rows]<=width)).any()]
    assert max(L)<=640
    batches=bins(train[rep[train]>=0])
    for seed in args.seeds:
        novel,loc,gate=aux[seed]
        new=novel+F.logsigmoid(-gate)
        target=tensor(y[nt:])[:,None]
        tgt=(new.masked_fill(loc!=target,-torch.inf)).amax(1)
        for kind in args.models:
            torch.manual_seed(seed)
            network=Personal().to(DEV)
            opt=torch.optim.AdamW(network.parameters(),lr=.005,weight_decay=.002)
            use={'simple':8,'plain':32,'matched':40,'shift':40,'counts':35,'nodirect':32}[kind]
            mask=(torch.arange(40,device=DEV)<use).float()
            if kind=='nodirect':
                mask[[6,7,24,25,26,27,28,31]]=0
            def logits(i,width):
                j=torch.arange(width,device=DEV)[None,:]
                valid=j<lens[i,None]
                x=X[(first[i,None]+j).masked_fill(~valid,0)]
                if kind=='shift':x=torch.cat([x[:,:,:32],x[:,:,40:]],2)
                else:x=x[:,:,:40]
                return network(G[i],x.float()*mask).masked_fill(~valid,-torch.inf)
            @torch.no_grad()
            def ranks(rows):
                network.eval()
                r=torch.zeros(len(rows),device=DEV,dtype=torch.long)
                for w,batch in bins(rows):
                    for i in batch.split(2048):
                        j=i-nt
                        old=logits(i,w).log_softmax(1)+F.logsigmoid(gate[j])
                        truth=torch.where(label[i]>=0,old.gather(1,label[i,None].clamp_min(0)).flatten(),tgt[j])
                        pos=1+(old>truth[:,None]).sum(1)+(new[j]>truth[:,None]).sum(1)
                        r[i-int(rows[0])]=pos.clamp_max(21)
                assert int(r.min())>0
                return r.cpu().numpy()
            best=-1.
            vals=[]
            for epoch in range(args.epochs):
                network.train()
                chunks=[]
                for w,rows in batches:
                    size=max(256,min(3072,95000//w))
                    chunks.extend((w,i) for i in rows[torch.randperm(len(rows),device=DEV)].split(size))
                for a in torch.randperm(len(chunks)).tolist():
                    w,i=chunks[a]
                    loss=F.cross_entropy(logits(i,w),label[i])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                rank=ranks(val)
                metric=float((rank==1).mean())
                vals.append(metric)
                if metric>best:
                    best=metric
                    state={k:v.detach().clone() for k,v in network.state_dict().items()}
                    ep=epoch+1
                    bestval=rank
            network.load_state_dict(state)
            tag=out/f'{kind}_{seed}'
            torch.save({'model':state,'mu':m,'variance':v,'variant':kind,'seed':seed},tag.with_suffix('.pt'))
            result={'city':city,'kind':kind,'seed':seed,'best_epoch':ep,'val_hr1':vals,
                    'validation':groups(bestval,freq[val],rep[val])}
            score=result['validation']['all']
            if args.test:
                rank=ranks(test)
                np.savez(tag.with_suffix('.npz'),r=rank,uid=u[q[test]],freq=freq[test],rep=rep[test],q=q[test])
                result['test']=groups(rank,freq[test],rep[test])
                score=result['test']['all']
            tag.with_suffix('.json').write_text(json.dumps(result,indent=2))
            print(city,kind,seed,'best',ep,'test' if args.test else 'val',score,'s',round(time.time()-start,1),flush=True)

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--cities',nargs='+',default=['NYC','TKY','CA'])
    arg.add_argument('--models',nargs='+',default=['matched','plain','shift','simple','counts','nodirect'])
    arg.add_argument('--seeds',type=int,nargs='+',default=[3407,12050,2026])
    arg.add_argument('--epochs',type=int,default=10)
    arg.add_argument('--test',action='store_true')
    opts=arg.parse_args()
    for name in opts.cities:run(name,opts)

"""NYC development pilot. Fit a small path decoder on V4 tuning users only.
No assignment logs enter the natural ranking task. No test loader or model selection.
"""
import json
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from pathlib import Path

from v4_rank import (ROOT, DEV, Frozen, CandidateMemory, choose_score, groups, tensor,
                     load_portable, load_data, warm_inputs, checkpoints, read_weight, tuning_users,
                     truncated_rank, values, metrics, paired)
OUT=ROOT.parent/"departure_v5"


def grouped_lse(x, pos, size):
    peak=x.new_full((len(x),size),-torch.inf)
    peak.scatter_reduce_(1,pos,x.detach(),reduce='amax')
    weight=(x-peak.gather(1,pos)).exp()
    total=torch.zeros_like(peak).scatter_add_(1,pos,weight)
    return peak + total.clamp_min(1.).log()


class PathChoice(nn.Module):
    """Three history groups. Role correction and entity correction conserve parent mass."""
    def __init__(self,context_dim):
        super().__init__()
        self.route=nn.Linear(context_dim,3)
        self.role=nn.Parameter(torch.zeros(3,2))
        self.entity=nn.Parameter(torch.zeros(3,5))
        nn.init.zeros_(self.route.weight)
        nn.init.zeros_(self.route.bias)

    def forward(self,base,group,cat,ncat,context,demand,spatial,habit,directed,reverse,omit=''):
        b=len(base)
        g=group.long()
        idx=g*ncat+cat[None]
        # Finite base logits and nonempty catalogs. Empty cells never get probability.
        role0=grouped_lse(base,idx,3*ncat)
        group0=grouped_lse(base,g,3)
        route=self.route(context).clamp(-1.,1.)
        group_lp=(group0+(0 if omit=='state' else route)).log_softmax(1)
        # Category prior is a directional lift vs comparable alternative origins.
        role_delta=(self.role[None,:,0,None]*demand[:,None]+
                    self.role[None,:,1,None]*demand[:,None]*context[:,0,None,None])
        role1=role0 if omit=='demand' else role0+role_delta.flatten(1).clamp(-1.,1.)
        # A prefix can have no older revisits. No destination gathers an empty
        # group's partition, but logsumexp(-inf,...) has an undefined derivative.
        cells=role1.view(b,3,ncat).masked_fill(~torch.isfinite(group0[:,:,None]),0.)
        norm=cells.logsumexp(2)
        role_lp=role1.gather(1,idx)-norm.gather(1,g)
        # Distinct forward and reverse terms, no reverse-negative assumption.
        correction=torch.zeros_like(base)
        for j,(name,v) in enumerate([("space",spatial),("habit",habit),("direction",directed),
                                     ("direction",reverse),("interaction",spatial*directed)]):
            if omit==name or (j==4 and omit in ("space","direction")):
                continue
            correction=correction+self.entity[:,j][g]*v
        entity=base+correction.clamp(-1.5,1.5)
        conditional=entity-grouped_lse(entity,idx,3*ncat).gather(1,idx)
        return group_lp.gather(1,g)+role_lp+conditional


def evidence(a,folder,rows,model):
    p,q,s,u,t,h=[a[k] for k in "p q s u t h".split()]
    pairs=q[s[q]==0]
    cat=model.cat
    n=len(cat)
    ncat=len(model.sizes)
    xy=model.xy
    train_from=tensor(p[pairs-1])
    train_to=tensor(p[pairs])
    flow=torch.zeros(n,n,device=DEV)
    flow.index_put_((train_from,train_to),torch.ones(len(pairs),device=DEV),accumulate=True)
    transitions=torch.zeros(n,ncat,device=DEV).scatter_add_(1,cat.expand(n,-1),flow)
    prior=(transitions.sum(0)+1)/(len(pairs)+ncat)
    # Smoothed reference from 16 nearby origins of the same function where possible.
    delta=[]
    for start in range(0,n,256):
        ix=torch.arange(start,min(start+256,n),device=DEV)
        d=torch.cdist(xy[ix],xy,compute_mode="donot_use_mm_for_euclid_dist")
        d+=2*(cat[ix,None]!=cat[None]).float()
        d.scatter_(1,ix[:,None],torch.inf)
        distance,other=d.topk(16,largest=False)
        ref=(transitions[other]/(1+distance[:,:,None])).sum(1)+12*prior
        ref=ref/ref.sum(1,keepdim=True)
        pos=transitions[ix]+12*ref
        delta.append(((pos/pos.sum(1,keepdim=True)).log()-ref.log()).clamp(-3,3))
    origin=tensor(p[q[rows]-1])
    demand=torch.cat(delta)[origin]
    # Normalize all context from prefix information only.
    g=a['G'][rows]
    context=np.load(folder/'context.npy')[rows]
    base=(np.expm1(g[:,1])+2)/(np.expm1(g[:,0])+8)
    streak=np.zeros(len(p),int)
    for j in np.unique(u*len(cat)+p,return_index=True)[1].tolist():
        streak[j]=1
    for j in range(1,len(p)):
        if streak[j] and u[j]==u[j-1]:
            streak[j]+=streak[j-1]
    ctx=tensor(np.column_stack([context[:,0],base,context[:,2]-base,context[:,3]-base,
        np.log1p(streak[q[rows]-1]),g[:,0]/5,g[:,5]/3,g[:,6]/3,g[:,8:12]]).astype("f"))
    return flow,origin,demand,ctx


@torch.no_grad()
def extract(seed,folder,a,rows):
    mode,files=checkpoints('NYC',seed)
    policy=json.loads((ROOT/'NYC'/f'policy_{seed}.json').read_text())
    assert all(policy['stamp'][k]==hashlib.sha256(p.read_bytes()).hexdigest() for k,p in files.items())
    warm=CandidateMemory().to(DEV).eval()
    w=read_weight(files['memory'])
    warm.load_state_dict(w['model'])
    _,forward=warm_inputs(folder,a,w)
    model,prefix=load_portable(folder,a,files['portable'])
    frozen=Frozen(folder,a,rows,mode,files)
    n=len(model.cat)
    ix=tensor(rows)
    base=torch.empty((len(rows),n),device=DEV)
    group=torch.full_like(base,2,dtype=torch.uint8)
    habit=torch.zeros_like(base,dtype=torch.float16)
    mem=np.load(folder/'mem.npy',mmap_mode="r")
    counts=tensor(mem[a['off'][rows[0]]:,0].copy())
    for width,index,bs in groups(np.diff(a['off'])[rows],np.arange(len(rows))):
        for r in index.split(min(512,bs)):
            i=ix[r]
            old,cond,rr,poi,ok=frozen(r,width)
            corr=torch.zeros_like(old)
            corr[rr,poi]=forward(warm,i,width).log_softmax(1)[ok]-cond[ok]
            args=prefix(i)
            port=model(*args)
            base[r]=choose_score(old,corr,port,model.cat,policy["selected"]).log_softmax(1)
            group[r[rr],poi]=1
            last=args[0]
            valid=last>=0
            group[r[:,None].expand_as(last)[valid],last[valid]]=0
            offset=(frozen.st[r,None]+torch.arange(width,device=DEV)[None])[ok]
            habit[r[rr],poi]=counts[offset]
    return base,group,habit,model


def run(seed,a,folder,rows,tune):
    base,group,habit,model=extract(seed,folder,a,rows)
    cat=model.cat
    y=tensor(a["p"][a["q"][rows]])
    with np.load(ROOT/'NYC'/f'val_{seed}.npz') as ref:
        assert np.array_equal(truncated_rank(base,y).cpu().numpy(),ref["selected"])
    flow,origin,demand,ctx=evidence(a,folder,rows,model)
    geo=model.xy
    def inputs(i):
        z=origin[i]
        spatial=(geo[z,0:1]-geo[:,0]).hypot(geo[z,1:2]-geo[:,1]).log1p()
        return (base[i],group[i],cat,len(model.sizes),ctx[i],demand[i],spatial,
                habit[i].float(),flow[z].log1p(),flow.T[z].log1p())
    torch.manual_seed(seed)
    net=PathChoice(ctx.shape[-1]).to(DEV)
    # Pilot, not selected on the check set. No early stopping, all weights start at zero.
    train=tensor(np.flatnonzero(tune))
    check=tensor(np.flatnonzero(~tune))
    opt=torch.optim.AdamW(net.parameters(),lr=.012,weight_decay=.03)
    for epoch in range(4):
        for i in train[torch.randperm(len(train),device=DEV)].split(384):
            out=net(*inputs(i))
            loss=F.nll_loss(out,y[i])+.012*sum(p.square().mean() for p in net.parameters())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    net.eval()
    result={}
    with torch.no_grad():
        for i in check.split(384):
            x=inputs(i)
            for name in ['v4','full','state','demand','space','direction','habit']:
                score=base[i] if name=='v4' else net(*x,omit=name)
                assert torch.isfinite(score).all() and score.logsumexp(1).abs().max()<1.e-4
                result.setdefault(name,[]).append(truncated_rank(score,y[i]))
    torch.save(net.state_dict(),OUT/f"pilot_{seed}.pt")
    observed=group.gather(1,y[:,None]).flatten()[check].cpu().numpy()
    print(seed,"pilot ready",flush=True)
    return {k:values(torch.cat(v).cpu().numpy()) for k,v in result.items()},observed


def main():
    folder,a=load_data("NYC")
    assert a['s'].max()==1
    rows=np.flatnonzero(a["s"][a["q"]]==1)
    uid=a["u"][a["q"][rows]]
    tune=tuning_users(uid)
    OUT.mkdir(exist_ok=True)
    seeds=(3407,12050,2026)
    res,groups_y=zip(*(run(s,a,folder,rows,tune) for s in seeds))
    ys=groups_y[0]
    assert all(np.array_equal(z,ys) for z in groups_y)
    assert np.array_equal(ys==2,a['repeat'][rows[~tune]]<0)
    uid=uid[~tune]
    summary=dict(seeds=seeds,tuning=int(tune.sum()),check=len(uid))
    for name,m in [('all',ys>=0),('recent',ys==0),('long',ys==1),('new',ys==2)]:
        mean={k:np.mean([r[k][m] for r in res],axis=0) for k in res[0]}
        summary[name]={k:dict(metrics=metrics(v),full_minus=paired(mean['full'],v,uid[m]),
                              ndcg10_per_seed=[float(r[k][m,3].mean()) for r in res]) for k,v in mean.items()}
        print(name,summary[name]['v4']['full_minus']['NDCG@10'],flush=True)
    (OUT/'nyc_choice.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()


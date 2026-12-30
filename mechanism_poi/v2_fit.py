"""Train v2 experts. Checkpoint selection only uses validation labels."""
import sys,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from departure_rank import Personal,mlp,tensor,DEV,OUT,standardize
V2=OUT.parent/'departure_v2'
SEEDS=[3407,12050,2026]
def stats(X):
    v,m=torch.var_mean(X,dim=0,unbiased=False)
    return m,v.sqrt().clamp_min(.08)
def scale(x,m,s):return ((x.float()-m)/s).clamp(-6,6)

class ReturnNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.ctx=nn.Linear(32,64)
        self.core=nn.Linear(40,64)
        self.evidence=nn.Linear(12,64,bias=False)
        self.weight=nn.Sequential(nn.Linear(6,12),nn.SiLU(),nn.Linear(12,1),nn.Sigmoid())
        self.out=nn.Sequential(nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
    def forward(self,g,x,mode,rel):
        v=self.ctx(g[:,None])+self.core(x[:,:,:40])
        z=x[:,:,40:]
        if mode=='base':return self.out(v).squeeze(-1)
        if mode=='before':z=z.clone();z[:,:,[6,7,8,9,10]]=0
        w=1 if mode=='flat' else self.weight(z[:,:1,:6])*rel
        return self.out(v+w*self.evidence(z)).squeeze(-1)

def aux(city,a):
    out=V2/city
    q,p,rep=a['q'],a['p'],a['repeat']
    split=a['s'][q]
    nt=int((split==0).sum())
    old=OUT/city
    g0=standardize(tensor(a['G']),nt)
    with np.load(out/'explore.npz') as f:
        rows=f['rows']
        g=np.column_stack((a['G'],np.load(out/'context.npy'),f['extra']))
        hd=f['head']
        tt=f['tail']
        feat=f['X']
    gm,gs=stats(tensor(g[:nt]))
    G=scale(tensor(g),gm,gs)
    n=int((split[rows]==0).sum())
    assert np.array_equal(rows[n:],np.arange(nt,len(q)))
    K=hd.shape[1]
    ix=np.concatenate([hd[n:],tt[n:,21:].astype('i')],1)
    np.save(out/'ids.npy',ix)
    label=tensor(np.where((hd[:n]==p[q[rows[:n]],None]).any(1),(hd[:n]==p[q[rows[:n]],None]).argmax(1),K))
    # Fit normalization on the training subset only. Half cache to stay inside 8GB.
    x=tensor(feat)
    xm,xs=stats(x[:n:4].reshape(-1,40).float())
    y=tensor((rep[:nt]>=0).astype('f'))
    t=tensor(tt)
    del feat
    for seed in SEEDS:
        torch.manual_seed(seed)
        gate=mlp(48,64).to(DEV)
        opt=torch.optim.AdamW(gate.parameters(),lr=.004,weight_decay=.001)
        for epoch in range(10):
            for i in torch.randperm(nt,device=DEV).split(2048):
                loss=F.binary_cross_entropy_with_logits(gate(G[i]).flatten(),y[i])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        scorer=mlp(40,64).to(DEV)
        opt=torch.optim.AdamW(scorer.parameters(),lr=.004,weight_decay=.001)
        def logits(i):return scorer(scale(x[i],xm,xs)).squeeze(-1)+x[i,:,0].float()
        for epoch in range(9):
            for i in torch.randperm(n,device=DEV).split(768):
                loss=F.cross_entropy(torch.cat([logits(i),t[i,:1]],1),label[i])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            v=torch.cat([logits(i) for i in torch.arange(n,len(rows),device=DEV).split(1024)])
            nl=torch.cat([v,t[n:,1:21]],1)-torch.cat([v,t[n:,:1]],1).logsumexp(1,keepdim=True)
            assert torch.isfinite(nl).all()
            np.savez(out/f'novel_{seed}.npz',e=nl.cpu().numpy(),gate=gate(G[nt:]).flatten().cpu().numpy())
        torch.save(dict(gate=gate.state_dict(),scorer=scorer.state_dict(),gm=gm,gs=gs,xm=xm,xs=xs),out/f'novel_{seed}.pt')
    del x
def run(city,modes):
    start=time.time()
    out=V2/city
    with np.load(OUT/city/'data.npz') as f:a=dict(f)
    if 'aux' in modes:aux(city,a);print(city,'exploration ready',time.time()-start,flush=True)
    if modes==['aux']:return
    q,rep,off=a['q'],a['repeat'],a['off']
    split=a['s'][q]
    nt=sum(split==0);nv=sum(split==1)
    g=tensor(np.column_stack([a['G'],np.load(out/'context.npy')]))
    gm,gs=stats(g[:nt]);G=scale(g,gm,gs)
    xx=tensor(np.load(OUT/city/'mem.npy'))
    z=tensor(np.load(out/'contrast.npy'))
    rel=tensor((z[off[:-1],5].float().sqrt()).cpu().numpy()).view(-1,1,1)
    step=max(1,off[nt]//250000)
    m,s=stats(torch.cat([xx[:off[nt]:step,:40],z[:off[nt]:step]],1).float())
    for b in xx.split(150000):b[:,:40].copy_(scale(b[:,:40],m[:40],s[:40]))
    for b in z.split(150000):b.copy_(scale(b,m[40:],s[40:]))
    L=np.diff(off)
    lens=tensor(L);first=tensor(off[:-1]);label=tensor(rep)
    def bins(rows):
        return [(w,tensor(rows[(L[rows]>lo)&(L[rows]<=w)])) for lo,w in zip([0,16,32,64,96,160,256,384],[16,32,64,96,160,256,384,640]) if ((L[rows]>lo)&(L[rows]<=w)).any()]
    batches=bins(np.flatnonzero((split==0)&(rep>=0)))
    for seed in SEEDS:
        for mode in modes:
            if mode=='aux':continue
            torch.manual_seed(seed)
            if mode=='old':
                w=torch.load(OUT/city/f'deploy_matched_{seed}.pt',weights_only=True,map_location=DEV)
                net=Personal().to(DEV);net.load_state_dict(w['personal'])
            else:net=ReturnNet().to(DEV)
            opt=torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.002)
            def scores(i,width):
                j=torch.arange(width,device=DEV)[None]
                valid=j<lens[i,None]
                idx=(first[i,None]+j).masked_fill(~valid,0)
                x=xx[idx][:,:,:40].float()
                val=net(G[i,:16],x) if mode=='old' else net(G[i],torch.cat([x,z[idx].float()],2),mode,rel[i])
                return val.masked_fill(~valid,-torch.inf)
            @torch.no_grad()
            def score(rows):
                outp=torch.full((len(rows),int(L[rows].max())),-torch.inf,device=DEV)
                for w,ids in bins(rows):
                    for i in ids.split(2048):
                        k=min(outp.size(1),w)
                        outp[i-int(rows[0]),:k]=scores(i,w).log_softmax(1)[:,:k]
                return outp
            if mode!='old':
                best=-1
                for epoch in range(10):
                    batches2=[]
                    for wid,rows in batches:
                        batches2.extend((wid,i) for i in rows[torch.randperm(len(rows),device=DEV)].split(max(256,min(3072,95000//wid))))
                    for b in torch.randperm(len(batches2)).tolist():
                        wid,i=batches2[b]
                        loss=F.cross_entropy(scores(i,wid),label[i])
                        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                    ids=np.flatnonzero((split==1)&(rep>=0))
                    v=score(np.arange(nt,nt+nv))[tensor(ids-nt)]
                    val=float((v.argmax(1)==label[tensor(ids)]).float().mean())
                    if val>best:
                        best=val;state={k:t.detach().clone() for k,t in net.state_dict().items()};ep=epoch+1
                net.load_state_dict(state)
                torch.save(dict(model=state,epoch=ep,gm=gm,gs=gs,m=m,s=s,mode=mode),out/f'{mode}_{seed}.pt')
            logits=score(np.arange(nt,len(q)))
            # Store top 20 of each branch. Exact merged top-20 never needs more.
            v,j=logits.topk(20,dim=1)
            idx=off[nt:-1,None]+j.cpu().numpy()
            ok=np.isfinite(v.cpu().numpy())
            ids=np.where(ok,a['ids'][np.where(ok,idx,0)],-1)
            np.savez(out/f'{mode}_{seed}.npz',v=v.cpu().numpy(),ids=ids)
            print(city,mode,seed,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    for name in ['CA']:run(name,sys.argv[1:] or ['aux','old','gated','flat','base','before'])

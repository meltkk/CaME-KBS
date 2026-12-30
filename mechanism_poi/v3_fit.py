"""Fit conditional exploration reranker using additional collaborative and discovery features."""
import time,sys
import numpy as np
import torch
from torch.nn import functional as F
from v2_fit import V2,SEEDS,tensor,DEV,mlp,stats,scale,OUT

def run(city):
    out=V2/city
    start=time.time()
    with np.load(OUT/city/'data.npz') as f:
        s,p,q,rep,off,ids=[f[k] for k in 's p q repeat off ids'.split()]
    with np.load(out/'discovery.npz') as f:
        rows=f['rows'];hd=f['head'];tt=f['tail']
        n=int((s[q[rows]]==0).sum())
        assert np.array_equal(rows[n:],np.flatnonzero(s[q]!=0))
        assert np.all(rep[rows[:n]]<0)
        x=tensor(f['X'])
    K=hd.shape[1]
    ix=np.column_stack((hd[n:],tt[n:,21:].astype('i')))
    assert np.all(np.diff(np.sort(ix,axis=1),axis=1)>0)
    block=np.repeat(np.arange(len(ix)),np.diff(off)[rows[n:]])
    assert not np.isin(block*100000+ids[off[rows[n]]:],(np.arange(len(ix))[:,None]*100000+ix).ravel(),kind='sort').any()
    np.save(out/'v3ids.npy',ix)
    hit=hd[:n]==p[q[rows[:n]],None]
    label=tensor(np.where(hit.any(1),hit.argmax(1),K))
    xm,xs=stats(x[:n:12].reshape(-1,56).float())
    t=tensor(tt)
    for seed in SEEDS:
        torch.manual_seed(seed)
        scorer=mlp(56,64).to(DEV)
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
            np.save(out/f'v3_{seed}.npy',nl.cpu().numpy())
        torch.save(dict(scorer=scorer.state_dict(),xm=xm,xs=xs),out/f'v3_{seed}.pt')
        print(city,'discovery',seed,round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for city in sys.argv[1:] or ['NYC','TKY','CA']:run(city)

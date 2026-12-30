"""Personal-first conditional ranker. Only training queries fit this expert."""
from pathlib import Path
import time
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from v2_fit import DEV, tensor, stats, scale
from v4_train import load_data
from v4_semantic import mapped_categories

OUT = Path("runs/departure_v51/NYC")
SEEDS = (3407, 12050, 2026)


class Novel(nn.Module):
    """A query-conditioned discovery residual over the cross-fitted V3 prior."""
    def __init__(self, classes):
        super().__init__()
        self.place = nn.Embedding(classes, 12)
        self.query = nn.Linear(32 + 12, 128)
        self.item = nn.Linear(56 + 12, 64)
        self.output = nn.Sequential(nn.SiLU(), nn.Dropout(.15), nn.Linear(64, 32),
                                    nn.SiLU(), nn.Linear(32, 1))

    def forward(self, context, src, target, feat):
        bias, gate = self.query(torch.cat([context, self.place(src)], 1)).chunk(2,1)
        item = self.item(torch.cat([feat, self.place(target)], -1))
        return self.output(item*(1+.5*gate[:,None].tanh()) + bias[:,None]).squeeze(-1)


def context(folder,a):
    return np.column_stack((a["G"],np.load(folder/"context.npy")))


def train():
    folder,a = load_data("NYC")
    assert a["s"].max()==1
    q,p = a["q"],a["p"]
    cat,names = mapped_categories(folder,a)
    with np.load(OUT/"train"/"discovery.npz") as f:
        rows=f["rows"]
        tr=np.flatnonzero(a["s"][q[rows]]==0)
        assert np.array_equal(tr,np.arange(len(tr)))
        rows=rows[tr]
        assert np.array_equal(rows,np.flatnonzero((a["s"][q]==0)&(a["repeat"]<0)))
        head=f["head"][tr]
        src=tensor(cat[p[q[rows]-1]])
        dest=tensor(cat[head])
        inp=tensor(f['X'][:len(rows)])
        tail=tensor(f["tail"][tr,:1])
    n,k=head.shape
    match=head==p[q[rows],None]
    y=tensor(np.where(match.any(1),match.argmax(1),k))
    g=tensor(context(folder,a)[rows])
    gm,gs=stats(g)
    mu,sd=stats(inp[::10].reshape(-1,56).float())
    g=scale(g,gm,gs)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=Novel(len(names)+1).to(DEV)
        opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.005)
        start=time.monotonic()
        for epoch in range(8):
            model.train()
            for i in torch.randperm(n,device=DEV).split(512):
                feat=inp[i].float()
                s=feat[...,0]+model(g[i],src[i],dest[i],scale(feat,mu,sd))
                # Outside-pool events contribute to probability assigned to the entire tail.
                full=F.cross_entropy(torch.cat([s,tail[i]],1),y[i])
                # Conditional competition against nearby and same-role rivals in the head.
                valid=y[i]<k
                chosen=y[i].clamp_max(k-1)
                same=dest[i]==dest[i].gather(1,chosen[:,None])
                close=feat[:,:,1]<feat[:,:,1].gather(1,chosen[:,None])+.45
                rivals=s.masked_fill(~(same|close),-torch.inf)
                hard=F.cross_entropy(rivals,chosen,reduction='none')
                loss=full+.25*(hard*valid).sum()/valid.sum().clamp_min(1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
                opt.step()
        torch.save(dict(model=model.state_dict(),mu=mu,sd=sd,gm=gm,gs=gs,names=names,
                        seed=seed,train_rows=n),OUT/f"novel_{seed}.pt")
        print("discovery",seed,n,int(match.any(1).sum()),round(time.monotonic()-start,1),flush=True)


@torch.no_grad()
def conditional(folder,a,rows,seed):
    w=torch.load(OUT/f"novel_{seed}.pt",weights_only=True,map_location=DEV)
    cat,names=mapped_categories(folder,a)
    assert names==w["names"]
    net=Novel(len(names)+1).to(DEV)
    net.load_state_dict(w["model"])
    net.eval()
    g=scale(tensor(context(folder,a)[rows]),w['gm'],w['gs'])
    src=tensor(cat[a["p"][a["q"][rows]-1]])
    scores=[]
    with np.load(folder/"discovery.npz") as f:
        assert np.array_equal(rows,f["rows"])
        head=tensor(f["head"].astype(np.int64))
        tail=tensor(f["tail"][:,:1])
        x=f["X"]
        cats=tensor(cat)
        for i in range(0,len(rows),512):
            sl=slice(i,i+512)
            feat=tensor(x[sl]).float()
            h=feat[...,0]+net(g[sl],src[sl],cats[head[sl]],scale(feat,w['mu'],w['sd']))
            scores.append(torch.cat([h,tail[sl]],1).log_softmax(1)[:,:-1])
    return head,torch.cat(scores)


if __name__=="__main__":
    import v3_discovery
    from v4_data import cache
    if not (OUT/"train"/"discovery.npz").is_file():
        v3_discovery.run("NYC",source=cache("NYC",False),dest=OUT/"train")
    train()


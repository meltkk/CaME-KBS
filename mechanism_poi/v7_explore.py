"""Fold-excluded, full-catalog conditional discovery. No shortlist labels or negatives."""
from pathlib import Path
import time
import numpy as np
from scipy.spatial.distance import cdist
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path("runs/departure_v7/NYC/explore")
SEED = 3407
BATCH = 160


def gpu(x):
    return torch.as_tensor(x, device="cuda")


class Catalog:
    """Only training visits outside the query fold supply collective evidence."""
    def __init__(self, a, f):
        u,p,q,s,h,d,cat = (a[k] for k in ("u","p","q","s","h","d","cat"))
        n,m,c = int(u.max())+1,len(cat),int(cat.max())+1
        self.cat = gpu(cat)
        fold = np.random.default_rng(501).permutation(n)%4
        keep = (s==0) & (fold[u]!=f)
        tr = keep[q]
        def counts(z,size):
            return gpu(np.bincount(z,minlength=size).astype("f"))
        visits = counts(u[keep]*m+p[keep],n*m).view(n,m)
        seen = (visits>0).float()
        self.seen = seen.half()
        pop,total = seen.sum(0),visits.sum(0)
        self.idf = (1+pop).pow(-.35)
        self.peer = F.normalize(seen*self.idf).half()
        self.genre = F.one_hot(self.cat,c).float().half()
        self.taste = F.normalize((self.seen @ self.genre).float().sqrt()).half()
        self.co = self.seen.T @ self.seen
        src,y = p[q[tr]-1],p[q[tr]]
        # Only completed training transitions enter the aggregate tables.
        novel = a["repeat"][np.flatnonzero(tr)] < 0
        edge = src*m+y
        self.flow = counts(edge,m*m).view(m,m).half()
        self.first = counts(edge[novel],m*m).view(m,m).half()
        prob = self.flow/(1+self.flow.sum(1,keepdim=True))
        self.hops = prob @ prob
        self.catflow = counts(cat[src]*c+cat[y],c*c).view(c,c)
        self.catfirst = counts((cat[src]*c+cat[y])[novel],c*c).view(c,c)
        self.hour = counts(h[keep].astype('i8')*m+p[keep],24*m).view(24,m)
        self.day = counts(d[keep]*m+p[keep],7*m).view(7,m)
        hour = torch.arange(24,device='cuda')
        smooth = ((torch.cos((hour[:,None]+1-hour)*np.pi/12)-1)*5).exp()
        self.hour = smooth @ self.hour
        self.hour_cat = self.hour @ self.genre.float()
        self.dist = gpu(cdist(a["xy"],a["xy"]).astype("f")).half()
        self.near = (.25+self.dist).reciprocal()
        density = (self.dist<.4).float()*(pop>0).float()
        local = density * (self.cat[:,None]==self.cat)
        cp = self.genre.float().T @ pop
        new = self.first.sum(0).float()
        self.attr = torch.stack([
            pop.log1p(),total.log1p(),(total/(1+pop)).log1p(),
            visits.max(0).values/(1+total),visits.square().sum(0)/(1+total.square()),
            (visits>1).sum(0)/(1+pop), (density @ pop).log1p(),
            (local @ pop).log1p(),density.sum(1).log1p(),local.sum(1).log1p(),
            (seen.T @ seen.sum(1).log1p())/(1+pop), cp[self.cat].log1p(),
            new.log1p(), new/(1+total), self.flow.sum(1).float().log1p(),
            (self.flow>0).sum(0).float().log1p()],1)
        self.pop = pop

    def encode(self,a,r):
        p,q,off,ids = (a[k] for k in ("p","q","off","ids"))
        end = q[r]-1
        origin = gpu(p[end])
        prev = gpu(ids[np.minimum(off[r]+1,off[r+1]-1)]).long()
        hour = gpu(a["h"][end]).long()
        day = gpu(a["d"][end]).long()
        lens = off[r+1]-off[r]
        ind = np.repeat(np.arange(len(r)),lens)
        pos = np.arange(len(ind))-np.repeat(lens.cumsum()-lens,lens)
        poi = ids[off[r[ind]]+pos]
        pref = torch.zeros((len(r),len(self.cat)),device="cuda",dtype=torch.float16)
        pref[gpu(ind),gpu(poi).long()] = gpu((1/(1+pos*.38)).astype("f")).half()
        visited = pref>0
        hist = visited.half()
        co = F.normalize(hist*self.idf).half() @ self.peer.T
        fast = F.normalize(pref*self.idf).half() @ self.peer.T
        genres = hist @ self.genre
        like = F.normalize(genres.float().sqrt()).half() @ self.taste.T
        who = gpu(a["u"][end])[:,None]
        for mat in (like,fast,co):
            mat.scatter_(1,who,0.)
        ca, cb = self.cat[origin], self.cat[prev]
        x = torch.empty((*visited.shape,32),dtype=torch.uint8,device="cuda")
        def log(i,z,scale=1):
            x[:,:,i] = (z.float().mul_(scale).log1p_().mul_(22)).clamp_(0,254).round_()
        log(0,self.dist[origin],10)
        log(1,self.dist[prev],10)
        log(2,self.flow[origin])
        log(3,self.flow.T[origin])
        log(4,self.first[origin])
        log(5,self.first.T[origin])
        log(6,self.flow[prev])
        log(7,self.co[origin])
        log(8,self.co[prev])
        log(9,self.hops[origin],1000)
        log(10,self.hops[prev],1000)
        log(11,hist @ self.near)
        log(12,pref @ self.near)
        log(13,(hist/(1+self.pop)).half() @ self.co)
        log(14,co @ self.seen,10)
        log(15,co.square() @ self.seen,100)
        log(16,fast.square() @ self.seen,100)
        log(17,(co*self.seen.T[origin]) @ self.seen,10)
        log(18,like.square() @ self.seen,10)
        log(19,F.normalize(co.float().pow(3),p=1).half() @ self.seen,100)
        log(20,genres[:,self.cat])
        log(21,(pref @ self.genre)[:,self.cat])
        log(22,self.catflow[ca][:,self.cat])
        log(23,self.catflow[cb][:,self.cat])
        log(24,self.catfirst[ca][:,self.cat])
        log(25,self.hour[hour])
        log(26,self.hour_cat[hour][:,self.cat])
        log(27,self.day[day])
        log(28,self.dist[origin],100)
        log(29,self.first[prev])
        log(30,(self.cat==ca[:,None]).float(),5)
        log(31,(self.cat==cb[:,None]).float(),5)
        x[:,:,0].masked_fill_(visited,255)
        return x


class Rank(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.dest = nn.Embedding(classes,12)
        self.origin = nn.Embedding(classes,12)
        self.ctx = nn.Linear(28,64)
        self.item = nn.Linear(28,32)
        self.pair = nn.Linear(32,32)
        self.head = nn.Sequential(nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))

    def forward(self,a,r,x,attr,cat):
        src = gpu(a["p"][a["q"][r]-1])
        shift,gate = self.ctx(torch.cat([gpu(a["G"][r]).float(),self.origin(cat[src])],1)).chunk(2,1)
        item = self.item(torch.cat([attr,self.dest(cat)],1))
        z = x.half()/22
        prior = .7*attr[:,0] - 1.6*z[:,:,0] + .7*z[:,:,2] + .4*z[:,:,3]
        hidden = self.pair(z) + item
        hidden = hidden*(1+.5*gate[:,None].tanh()) + shift[:,None]
        return prior + self.head(hidden).squeeze(2).float()


def chunks(rows):
    for i in range(0,len(rows),BATCH):
        yield rows[i:i+BATCH]


def train(a):
    assert a["s"].max()==1
    torch.manual_seed(SEED)
    start = time.monotonic()
    rows = np.flatnonzero((a["s"][a["q"]]==0)&(a["repeat"]<0))
    assert len(rows)==22322
    fold = np.random.default_rng(501).permutation(a["u"].max()+1)[a["u"][a["q"][rows]]]%4
    blocks = []
    for f in range(4):
        enc = Catalog(a,f)
        cat = enc.cat
        for r in chunks(rows[fold==f]):
            x = enc.encode(a,r)
            y = gpu(a["p"][a["q"][r]])
            assert not (x[:,:,0].gather(1,y[:,None])==255).any()
            blocks.append((r,x.cpu(),y,enc.attr))
        del enc
        torch.cuda.empty_cache()
        print("encoded",f,round(time.monotonic()-start,1),flush=True)
    model = Rank(int(cat.max())+1).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda",init_scale=256)
    for ep in range(12):
        total = 0.
        if ep==9:
            opt.param_groups[0]["lr"] = .0015
        for j in torch.randperm(len(blocks)).tolist():
            r,raw,y,attr = blocks[j]
            x = raw.cuda()
            with torch.autocast("cuda",dtype=torch.float16):
                score = model(a,r,x,attr,cat)
                loss = F.cross_entropy(score.masked_fill(x[:,:,0]==255,-torch.inf),y)
            total = total+loss.detach()*len(r)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(),4.)
            scaler.step(opt)
            scaler.update()
        print("epoch",ep,"loss",float(total/len(rows)),"sec",round(time.monotonic()-start,1),
              "peak MB",torch.cuda.max_memory_allocated()//1000000,flush=True)
        assert torch.isfinite(total)
        if ep in (5,8,11):
            OUT.mkdir(parents=True,exist_ok=True)
            torch.save(dict(state=model.state_dict(),seed=SEED,n=len(rows),epochs=ep+1),
                       OUT/"expert.pt")


@torch.no_grad()
def scores(folder,a,rows,seed):
    """Shared expert for each base seed. Caller masks prior visits before normalization."""
    w = torch.load(OUT/"expert.pt",map_location="cuda",weights_only=True)
    enc = Catalog(a,4)
    with torch.random.fork_rng(devices=[]):
        model = Rank(int(enc.cat.max())+1).cuda()
    model.load_state_dict(w["state"])
    model.eval()
    out = torch.empty((len(rows),len(enc.cat)),device="cuda")
    with torch.autocast("cuda",dtype=torch.float16):
        for i,r in enumerate(chunks(rows)):
            x = enc.encode(a,r)
            z = model(a,r,x,enc.attr,enc.cat)
            out[i*BATCH:i*BATCH+len(r)] = z
    assert torch.isfinite(out).all()
    return out


def validate(folder,a):
    rows = np.flatnonzero(a["s"][a["q"]]==1)
    ix = np.flatnonzero(a["repeat"][rows]<0)
    r = rows[ix]
    z = scores(folder,a,r,SEED)
    for i,j in enumerate(r):
        z[i,gpu(a["ids"][a["off"][j]:a["off"][j+1]]).long()] = -torch.inf
    top = z.topk(20,dim=1).indices
    y = gpu(a["p"][a["q"][r]])[:,None]
    with np.load(folder/"discovery.npz") as f:
        assert np.array_equal(f["rows"],rows)
        head = gpu(f["head"][ix]).long()
    hit = top==y
    inside = (head==y).any(1)
    for mask in (torch.ones_like(inside),inside,~inside):
        print("validation",int(mask.sum()),"hits 1/10/20",[int(hit[mask,:k].sum()) for k in (1,10,20)],
              "ndcg10",float((hit[mask,:10]/torch.arange(2,12,device="cuda").log2()).sum()/mask.sum()*100))


if __name__=="__main__":
    folder = Path("runs/departure_v4/NYC/through_val")
    with np.load(folder/"data.npz") as f:
        a = dict(f)
    train(a)
    validate(folder,a)

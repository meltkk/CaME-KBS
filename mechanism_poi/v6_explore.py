"""NYC within-head discovery expert with user-fold cross-fitted peer evidence."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial.distance import cdist

OUT = Path("runs/departure_v6/NYC/explore")
SEEDS = (3407, 12050, 2026)
DEV = "cuda"


def gpu(x):
    return torch.as_tensor(x, device=DEV)


@torch.no_grad()
def peer_features(a, rows, head):
    u, p, s, q, off, ids = (a[k] for k in ("u", "p", "s", "q", "off", "ids"))
    n, m = int(u.max())+1, len(a["cat"])
    cat = gpu(a["cat"]).long()
    # Distance in km. Compute differences before converting the projected coordinates.
    dist = gpu(cdist(a["xy"], a["xy"]).astype("f"))
    samecat = cat[:, None] == cat[None, :]
    folds = np.random.default_rng(501).permutation(n) % 4
    fold = np.where(s[q[rows]] == 0, folds[u[q[rows]]], 4)
    out = None
    for f in np.unique(fold):
        keep = (s == 0) & (folds[u] != f)
        counts = np.bincount(u[keep]*m + p[keep], minlength=n*m).reshape(n, m)
        visits = gpu(counts.astype("f"))
        seen = (visits > 0).float()
        pop, total = seen.sum(0), visits.sum(0)
        # Destination concentration, repeat use and availability of close substitutes.
        frequent = (visits > 1).float()
        density = (dist < .35).float() * (pop > 0).float()
        stat = torch.stack([
            visits.max(0).values / (1+total), visits.square().sum(0) / (1+total.square()),
            frequent.sum(0)/(1+pop), (total/(1+pop)).log1p(),
            (density @ pop).log1p(), (density * samecat @ pop).log1p(),
            density.sum(1).log1p(), (density * samecat).sum(1).log1p(),
            (seen.T @ seen.sum(1).log1p())/(1+pop),
        ], 1)
        idf = (1 + pop).pow(-.35)
        peer = F.normalize(seen * idf)
        genre = F.one_hot(cat).float()
        peer_cat = F.normalize((seen @ genre).sqrt())
        for ii in np.array_split(np.flatnonzero(fold == f), int((fold == f).sum())//512 + 1):
            r = rows[ii]
            dest = head[gpu(ii)]
            src = gpu(p[q[r]-1])
            # off/ids lists the distinct visible POIs in most-recent-first order.
            lens = off[r+1] - off[r]
            ind = np.repeat(np.arange(len(r)), lens)
            pos = np.arange(len(ind)) - np.repeat(lens.cumsum()-lens, lens)
            poi = ids[off[r[ind]] + pos]
            pref = torch.zeros((len(r), m), device=DEV)
            pref[gpu(ind), gpu(poi).long()] = gpu((1/(1+pos*.20)).astype("f"))
            hist = (pref > 0).float()
            similarity = F.normalize(hist * idf) @ peer.T
            recent = F.normalize(pref * idf) @ peer.T
            taste = F.normalize((hist @ genre).sqrt()) @ peer_cat.T
            # Hold out the current user also from the validation-time neighbor vote.
            own = gpu(u[q[r]])[:, None]
            for mat in (similarity, recent, taste):
                mat.scatter_(1, own, 0.)
            nearest = similarity.topk(12, dim=1)
            votes = seen[nearest.indices[:, :, None], dest[:, None, :]]
            strong = (votes * nearest.values[:, :, None]).amax(1)
            shared = seen[:, src].T
            def support(w, table=seen):
                return ((w @ table).gather(1, dest)*10).log1p()
            novel = torch.stack([
                strong, votes.sum(1).log1p(), support(similarity),
                support(similarity.square()), support(recent.square()),
                support(taste.square()), support(taste*similarity),
                support(shared*similarity), support(shared*taste),
                support(similarity.square(), frequent),
                support((similarity*recent).square()*20),
                support(F.normalize(similarity.pow(3),p=1), visits.log1p()),
                support(F.normalize(recent.pow(3),p=1)),
                (dist[src[:, None], dest]*100).log1p(),
                support(pref, density.T), support(hist, (density * samecat).T),
            ], 2)
            feat = torch.cat((stat[dest], novel), dim=2)
            if out is None:
                out = torch.empty((len(rows), *feat.shape[1:]), device=DEV, dtype=torch.float16)
            out[gpu(ii)] = feat.half()
    return out


class Ranker(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim,64),nn.SiLU(),nn.Dropout(.12),
                                 nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))

    def forward(self, x, mean, std):
        x = x.float()
        return x[:,:,0] + self.mlp(((x-mean)/std).clamp(-6,6)).squeeze(-1)


def train(a):
    assert a["s"].max() <= 1
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load("runs/departure_v51/NYC/train/discovery.npz") as f:
        rows = np.flatnonzero((a["s"][a["q"]]==0) & (a["repeat"]<0))
        assert np.array_equal(f["rows"][:len(rows)], rows)
        hit = f["head"][:len(rows)] == a["p"][a["q"][rows], None]
        take = np.flatnonzero(hit.any(1))
        target = gpu(hit[take].argmax(1))
        rows = rows[take]
        head = gpu(f["head"][take]).long()
        x = gpu(f["X"][take])
    x = torch.cat((x, peer_features(a, rows, head)), 2)
    sd, mu = torch.std_mean(x[::5].float(), (0,1))
    sd = sd.clamp_min(.05)
    print("train head hits", len(rows), "features", x.shape[-1], flush=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Ranker(x.shape[-1]).to(DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.008)
        for epoch in range(12):
            for i in torch.randperm(len(rows),device=DEV).split(384):
                loss = F.cross_entropy(model(x[i],mu,sd),target[i])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
                opt.step()
        torch.save(dict(seed=seed, state=model.state_dict(), mu=mu, sd=sd,
                        n=len(rows)), OUT/f"expert_{seed}.pt")
        print("trained",seed,flush=True)


@torch.no_grad()
def scores(folder, a, rows, seed):
    w = torch.load(OUT/f"expert_{seed}.pt", weights_only=True, map_location=DEV)
    model = Ranker(len(w["mu"])).to(DEV)
    model.load_state_dict(w["state"])
    model.eval()
    with np.load(Path(folder)/"discovery.npz") as f:
        assert np.array_equal(f["rows"],rows) and (a["s"][a["q"][rows]]>0).all()
        head = gpu(f["head"]).long()
        x = f["X"]
    extra = peer_features(a,rows,head)
    chunks = []
    for i in range(0,len(rows),512):
        sl = slice(i,i+512)
        feat = torch.cat((gpu(x[sl]),extra[sl]),2)
        chunks.append(model(feat,w["mu"],w["sd"]))
    return head, torch.cat(chunks)


if __name__ == "__main__":
    folder = Path("runs/departure_v4/NYC/through_val")
    with np.load(folder/"data.npz") as f:
        a = dict(f)
    train(a)
    rows = np.flatnonzero(a["s"][a["q"]] == 1)
    novel = gpu(a["repeat"][rows]<0)
    for seed in SEEDS:
        head, s = scores(folder,a,rows,seed)
        target = gpu(a["p"][a["q"][rows]])[:,None]
        match = head.gather(1,s.argsort(1,descending=True)) == target
        print("val novel",seed,int(novel.sum()),"hits at 1,10,20,192",
              [int(match[novel,:k].sum()) for k in (1,10,20,192)],flush=True)

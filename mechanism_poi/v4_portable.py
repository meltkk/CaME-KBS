"""Portable, full-catalog next-POI head.

Only category vocabulary is learned. Catalog row numbers are lookup addresses for
static attributes and equality tests within a prefix. Recreate with the target
catalog and the same *semantically aligned* category vocabulary before loading
weights. Never use a target city's unrelated integer category IDs as shared IDs.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def _catalog(cat, xy, neighbors):
    """Static k-neighbor summaries. Keep only O(M k) results, even on CPU."""
    cat = torch.as_tensor(cat, device="cpu", dtype=torch.long).clone()
    coords = torch.as_tensor(xy, device="cpu", dtype=torch.float64)
    n = cat.numel()
    if cat.ndim != 1 or n == 0 or cat.min() < 0 or coords.shape != (n, 2):
        raise ValueError("Expected category[M] >= 0 and projected xy[M,2] in km")
    if neighbors < 1 or not torch.isfinite(coords).all():
        raise ValueError("Use finite coordinates and a positive neighbor count")
    # Center in double precision before converting large projected coordinates.
    xy = (coords - coords.mean(0)).float()
    k = min(neighbors, n - 1)
    if k == 0:
        return dict(cat=cat, xy=xy, radius=torch.ones(1), near_cat=cat[:, None],
                    near_weight=torch.zeros(1, 1), density=torch.zeros(1, 5))

    dist, near = [], []
    for i in range(0, n, 256):
        block = xy[i:i + 256]
        pair = torch.cdist(block, xy, compute_mode="donot_use_mm_for_euclid_dist")
        pair[:, i:i + len(block)].fill_diagonal_(torch.inf)
        values, idx = pair.topk(k, dim=1, largest=False)
        near.append(idx)
        dist.append(values)
    near, dist = torch.cat(near), torch.cat(dist)
    radius = dist[:, -1].clamp_min(.05)
    ids = cat[near]
    # Local availability, same-role competition and a distance-weighted
    # bag of surrounding functions at a density-adapted neighborhood scale.
    w = (-2 * dist / radius[:, None]).softmax(1)
    same = (ids == cat[:, None]).float()
    density = torch.stack((radius.log(), dist[:, 0].log1p(),
                           (w * same).sum(1), ((dist < .25) * same).sum(1).log1p(),
                           ((dist < 1.) * same).sum(1).log1p()), 1)
    return dict(cat=cat, xy=xy, radius=radius, near_cat=ids, near_weight=w, density=density)


class _ThreeScales(nn.Module):
    """Three independent GRU cells with trainable temporal and spatial decay."""

    def __init__(self, dim):
        super().__init__()
        width = math.ceil(dim / 3)
        self.in_gates = nn.Linear(dim, 9 * width)
        self.recurrent = nn.Parameter(torch.empty(3, width, 3 * width))
        nn.init.uniform_(self.recurrent, -width ** -.5, width ** -.5)
        self.scales = nn.Parameter(torch.tensor([[3., 36., 504.], [2., 25., 500.]]).log())
        self.read = nn.Sequential(nn.Linear(width * 3 + dim, dim), nn.LayerNorm(dim))

    def forward(self, x, gap, distance, valid):
        batch, steps, dim = x.shape
        state = x.new_zeros(3, batch, self.recurrent.size(1))
        if steps == 0:
            return self.read(x.new_zeros(batch, state.size(-1) * 3 + dim))
        gates = self.in_gates(x).view(batch, steps, 3, -1).permute(1, 2, 0, 3).contiguous()
        tau, rho = self.scales.exp().clamp_min(.01).unbind()
        decay = (-(gap[..., None] / tau + distance[..., None] / rho)).exp()
        decay = decay.permute(1, 2, 0).unsqueeze(-1)
        keep = valid.t()[:, None, :, None]
        # One batched recurrent projection for all timescales at each step.
        for g, f, ok in zip(gates.unbind(), decay.unbind(), keep.unbind()):
            old = state * f
            r, z, n = g.chunk(3, -1)
            hr, hz, hn = torch.bmm(old, self.recurrent).chunk(3, -1)
            update = (z + hz).sigmoid()
            new = (n + (r + hr).sigmoid() * hn).tanh()
            state = torch.where(ok, new + update * (old - new), state)
        pool = (x * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return self.read(torch.cat((state.transpose(0, 1).reshape(batch, -1), pool), 1))


class PortableV4(nn.Module):
    """Category and relative-geometry choice model with optional frozen V3 fusion.

    Inputs poi,t,h,d are [B,L] left-padded histories in chronological order,
    ending at the observed origin. Padding is poi=-1. Time t is elapsed hours
    on a common timeline. h and d are the clock hour and weekday. Pass the
    same category mapping and n_categories when transferring models.
    """

    def __init__(self, cat, xy, dim=96, n_categories=None, neighbors=16, chunk=2048):
        super().__init__()
        if dim < 4 or chunk < 1:
            raise ValueError("dim must be >= 4 and chunk must be positive")
        self.chunk = chunk
        for key, value in _catalog(cat, xy, neighbors).items():
            self.register_buffer(key, value, persistent=False)
        c = int(self.cat.max()) + 1
        if n_categories is not None:
            if n_categories < c:
                raise ValueError("Catalog category absent from the shared dictionary")
            c = int(n_categories)
        self.register_buffer("sizes", torch.bincount(self.cat, minlength=c), persistent=False)
        width = max(8, dim // 3)
        self.semantic = nn.Embedding(c, width)
        self.meta = nn.Sequential(nn.Linear(2 * width + 5, dim), nn.SiLU(), nn.LayerNorm(dim))
        self.observation = nn.Sequential(nn.Linear(dim + 10, dim), nn.SiLU())
        self.history = _ThreeScales(dim)
        self.before_cat = nn.Linear(dim, c)
        self.before_range = nn.Linear(dim, 5)
        self.gate = nn.Linear(dim * 2 + 3, dim)
        self.change = nn.Sequential(nn.Linear(dim * 2, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.after = nn.LayerNorm(dim)
        self.activity = nn.Linear(dim, c, bias=False)
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim, bias=False)
        self.geo = nn.Linear(dim, 4)
        self.memory = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
        self.repeat_gain = nn.Parameter(torch.tensor(4.))
        self.immediate = nn.Parameter(torch.tensor(-3.))
        # Constrained class temperatures, size corrections and supply feedback.
        self.choice = nn.Parameter(torch.tensor([0., -1.5, .4]).repeat(c, 1))
        self.v3_logit = nn.Parameter(torch.tensor(math.log(9.)))

    def catalog_features(self):
        surrounding = F.embedding_bag(self.near_cat, self.semantic.weight, mode="sum",
                                      per_sample_weights=self.near_weight)
        return self.meta(torch.cat((self.semantic(self.cat), surrounding, self.density), 1))

    def _encode(self, ids, valid, t, h, day, catalog):
        xy = self.xy[ids]
        prev = valid & F.pad(valid[:, :-1], (1, 0))
        disp = F.pad(xy.diff(dim=1), (0, 0, 1, 0)) * prev[..., None]
        distance = torch.linalg.vector_norm(disp, dim=-1)
        vec = disp / distance.clamp_min(.001).unsqueeze(-1)
        turn = (vec * F.pad(vec[:, :-1], (0, 0, 1, 0))).sum(-1)
        gap = F.pad(t.diff(dim=1), (1, 0)).clamp_min(0.) * prev
        clock = h * (math.pi / 12)
        week = day * (2 * math.pi / 7)
        features = torch.stack((clock.sin(), clock.cos(), week.sin(), week.cos(),
                                gap.log1p(), distance.log1p(), turn, prev.float(),
                                (distance > .001).float(), (day >= 5).float()), -1)
        event = self.observation(torch.cat((catalog[ids], features), -1)) * valid[..., None]
        # The pre-origin state never reads any field from the final column.
        pre = self.history(event[:, :-1], gap[:, :-1], distance[:, :-1], valid[:, :-1])
        prior = self.before_cat(pre).float()
        ranges = self.before_range(pre).float()
        region = (distance[:, -1:] > distance.new_tensor([.1, .5, 2., 10.])).sum(-1)
        s_cat = F.cross_entropy(prior, self.cat[ids[:, -1]], reduction="none")
        s_dist = F.cross_entropy(ranges, region, reduction="none")
        available = prev[:, -1].float()
        surprise = torch.stack((s_cat * available, s_dist * available, available), 1)
        pair = torch.cat((pre, event[:, -1]), 1)
        gate = self.gate(torch.cat((pair, surprise.detach()), 1)).sigmoid()
        post = self.after(pre + gate * self.change(pair))
        aux = dict(pre_state=pre, catalog=catalog, post_state=post, gate=gate,
                   prior_loss=((s_cat + s_dist) * available).sum() / available.sum().clamp_min(1))
        return post, prior, vec[:, -1], aux

    def _utility(self, post, catalog, origin, known, heading):
        query = self.query(post) / math.sqrt(post.size(1))
        key = self.key(catalog)
        a, b, c, e = self.geo(post).float().split(1, 1)
        a, b = F.softplus(a + .8), F.softplus(b)
        center = self.xy[origin]
        radius = self.radius[origin, None]
        blocks = []
        for pos in range(0, len(catalog), self.chunk):
            block = slice(pos, pos + self.chunk)
            utility = (query @ key[block].T).float()
            dx = self.xy[None, block, 0] - center[:, :1]
            dy = self.xy[None, block, 1] - center[:, 1:]
            d = (dx.square() + dy.square()).sqrt()
            align = (dx * heading[:, :1] + dy * heading[:, 1:]) / d.clamp_min(.001)
            geo = (-a * torch.log1p(d) - b * torch.log1p(d / radius)
                   + c.tanh() * align + e.tanh() * torch.exp(-d / radius))
            blocks.append(utility + geo * known[:, None])
        return torch.cat(blocks, 1)

    def _remember(self, utility, ids, valid, t, h, day):
        # Each previous occurrence votes for its destination according to the
        # time, periodicity and route that preceded that occurrence.
        origin = ids[:, -1:]
        age = (t[:, -1:] - t).clamp_min(0)
        prev = F.pad(ids[:, :-1], (1, 0))
        pair = valid & F.pad(valid[:, :-1], (1, 0))
        clock = ((h[:, -1:] - h) * (math.pi / 12)).cos()
        match = (prev == origin) & pair
        feats = torch.stack((age.log1p(), clock, (day == day[:, -1:]).float(),
                             (ids == origin).float(), match.float(), pair.float(),
                             ((self.cat[prev] == self.cat[origin]) & pair).float(),
                             ((self.cat[ids] == self.cat[origin]) & valid).float()), -1)
        votes = (self.memory(feats).squeeze(-1).float() + 1.5 * match).clamp(-5, 5).exp()
        mass = torch.zeros_like(utility).scatter_add(1, ids, votes * valid)
        boost = F.softplus(self.repeat_gain) * mass.log1p().clamp_max(4.)
        return (utility + boost).scatter_add(1, origin, self.immediate * valid[:, -1:])

    def _choice(self, utility, activity):
        # Stable segmented logsumexp. Detached group maxima are only shifts.
        temp, eta, beta = self.choice.float().unbind(1)
        temp = .5 + temp.sigmoid()
        idx = self.cat.expand(len(utility), -1)
        scaled = utility / temp[self.cat]
        maxima = torch.full_like(activity, -torch.inf)
        maxima.scatter_reduce_(1, idx, scaled.detach(), reduce="amax")
        maxima = maxima.masked_fill(self.sizes == 0, 0.)
        sums = torch.zeros_like(activity).scatter_add(1, idx, (scaled - maxima[:, self.cat]).exp())
        norm = sums.clamp_min(1.).log() + maxima
        supply = temp * (norm - eta.sigmoid() * self.sizes.clamp_min(1).float().log())
        q = activity + F.softplus(beta) * supply
        logq = q.masked_fill(self.sizes == 0, -torch.inf).log_softmax(1)
        return scaled + (logq - norm)[:, self.cat], logq

    def _fuse(self, logp, v3_logp, cold_user, cold_poi):
        if v3_logp.shape != logp.shape:
            raise ValueError("Expected v3_logp[B,M]")
        prior = v3_logp.detach().float()
        warm = torch.isfinite(prior) & ~cold_user[:, None]
        if cold_poi is not None:
            warm = warm & ~cold_poi.bool()
        # The portable mass of cold items is preserved exactly. V3 can only
        # redistribute probability within the set that has prior evidence.
        alpha = self.v3_logit.sigmoid()
        score = torch.lerp(logp, torch.where(warm, prior, logp), alpha)
        safe = warm | ~warm.any(1, keepdim=True)
        def partition(x):
            return torch.logsumexp(x.masked_fill(~safe, -torch.inf), 1, keepdim=True)
        return torch.where(warm, score + partition(logp) - partition(score), logp)

    def forward(self, poi, t, h, d, v3_logp=None, *, cold_user=None, cold_poi=None, return_aux=False):
        """Return normalized [B,M] log probabilities, optionally with diagnostics.

        cold_user[B] suppresses the pre-origin events and the frozen V3 path.
        cold_poi[M] or [B,M] disables V3 scores for specified candidates. Remove
        newly unavailable events upstream as well if simulating missing logs.
        Precompute any external V3 evidence on the appropriate visible graph.
        """
        if poi.ndim != 2 or not poi.size(1) or any(x.shape != poi.shape for x in (t, h, d)):
            raise ValueError("poi, t, h and d must have equal [batch,length] shape, length >= 1")
        valid = poi >= 0
        if cold_user is None:
            cold_user = torch.zeros_like(valid[:, -1])
        else:
            if cold_user.shape != poi.shape[:1]:
                raise ValueError("Expected cold_user[batch]")
            cold_user = cold_user.bool()
            valid[:, :-1] &= ~cold_user[:, None]
        if cold_poi is not None and cold_poi.shape not in ((len(self.cat),), (poi.size(0), len(self.cat))):
            raise ValueError("Expected cold_poi[catalog] or cold_poi[batch,catalog]")
        ids = poi.long().masked_fill(~valid, 0)
        t, h, d = (x.masked_fill(~valid, 0).float() for x in (t, h, d))
        catalog = self.catalog_features()
        post, prior, heading, aux = self._encode(ids, valid, t, h, d, catalog)
        utility = self._utility(post, catalog, ids[:, -1], valid[:, -1], heading)
        utility = self._remember(utility, ids, valid, t, h, d)
        activity = prior + self.activity(post - aux["pre_state"]).float()
        logp, logq = self._choice(utility, activity)
        if v3_logp is not None:
            logp = self._fuse(logp, v3_logp, cold_user, cold_poi)
        if return_aux:
            aux["portable_logq"] = logq
            return logp, aux
        return logp


"""Prefix-only candidate retrieval, temporal matching and directed cohort evidence."""
import time
import numpy as np
from numba import njit, prange, set_num_threads
from scipy.sparse import csr_matrix
import torch
from torch import nn

from departure_data import dist

WIDTH = 44


@njit(parallel=True)
def match(rows, u, p, t, h, d, cat, same, xy, q, off, ids, flow, co, pop, hours, out):
    """Pool past arrivals by time, preceding route, and repeated-visit interval.

    Neither the real future time nor the future place is an input to the kernel.
    """
    for ii in prange(len(rows)):
        i = rows[ii]
        c = q[i] - 1
        a = p[c]
        b = c - 1 if c > 0 and u[c - 1] == u[c] else c
        start = off[i]
        size = off[i + 1] - start
        record = np.zeros((size, 30))
        slot = {np.int64(ids[start + k]): k for k in range(size)}
        session = True
        da = dist(xy, p[b], a)
        dt = t[c] - t[b]
        j = c
        while j >= 0 and u[j] == u[c]:
            z = p[j]
            m = record[slot[z]]
            age = t[c] - t[j]
            wk = (d[c] < 5) == (d[j] < 5)
            day = d[c] == d[j]
            # Test candidate-specific daily phases marginalizing over multiple plausible lags.
            phase = (h[j] - h[c]) * np.pi / 12
            hour = np.exp(9 * (np.cos(phase - .4) - 1))
            m[0] += hour * (1 if wk else .1)
            m[1] += np.exp(3 * (np.cos(phase - 1.45) - 1)) * (1 if wk else .1)
            m[2] += hour * day
            m[3] += day
            m[4] += wk
            m[5] += session
            m[6] += np.exp(-age / 48) * hour
            m[7] += np.exp(-abs(age - 24) / 3)
            m[8] += np.exp(-abs(age - 168) / 5)
            m[9] += np.exp(-age / 24)
            m[10] += np.exp(-age / 720)
            if m[11] == 0:
                m[12] = age
                m[13] = day
                m[14] = wk
                m[15] = session
                m[16] = same[j]
            elif m[11] == 1:
                m[17] = age - m[12]
            m[11] += 1
            if same[j]:
                src = p[j - 1]
                depart = np.exp(6 * (np.cos((h[c] - h[j-1]) * np.pi / 12) - 1))
                lag = np.log1p(t[j] - t[j-1])
                before = j - 2 if j >= 2 and u[j - 2] == u[c] else j - 1
                prevgap = t[j - 1] - t[before]
                context = np.exp(-abs(np.log1p(prevgap) - np.log1p(dt)))
                near = 1. / (.2 + dist(xy, a, src))
                route = 1. / (.2 + dist(xy, p[b], p[before]))
                m[18] += lag
                m[19] += (src == a) * day
                m[20] += (src == a) * depart * np.exp(-age/720)
                m[21] += (src == a) * np.exp(-age/72)
                m[22] += (src == a) * context * depart * route
                m[23] += near * depart * route * context * (1 if wk else .2)
                m[24] += near * depart
                m[25] += (src == p[b]) * depart
                m[26] += (cat[src] == cat[a]) * depart
                m[27] += (src == a) * (not same[j-1]) * (not same[c])
                m[28] += (src == a) * (p[before] == p[b])
                m[29] += (src == a) * (same[j-1] == same[c]) * context
            session = session and same[j]
            j -= 1
        for k in range(size):
            z = ids[start + k]
            row = out[start + k]
            m = record[k]
            for l in range(30):
                row[l] = np.log1p(m[l])
            dz = dist(xy, a, z)
            bz = dist(xy, p[b], z)
            row[30] = np.log1p(m[12]) - np.log1p(m[17])
            row[31] = m[0] / m[11]
            row[32] = m[4] / m[11]
            row[33] = (bz*bz - da*da - dz*dz)/(2*da*dz) if min(da, dz) > .02 else 0
            row[34] = np.log1p(dz*10) - np.log1p(bz*10)
            row[35] = np.log1p(flow[a,z])
            row[36] = np.log1p(flow[z,a])
            row[37] = np.log1p(co[a,z])
            row[38] = np.log1p(pop[z])
            row[39] = np.log1p(flow[p[b],z])
            row[40] = np.log1p(100*flow[a,z]/(1+pop[z]))
            row[41] = np.log1p(hours[int(h[c])//3,z])
            row[42] = np.log1p(hours[(int(h[c])//3+1)%8,z])
            row[43] = np.log1p(10*co[a,z]/(1+pop[a]))


def build_memory(folder, a):
    file = folder / "matched_v4.npy"
    if file.exists():
        return
    set_num_threads(5)
    start = time.time()
    u, p, h, q, s, ids = [a[k] for k in "u p h q s ids".split()]
    n = len(a["cat"])
    folds = np.random.default_rng(501).permutation(u.max() + 1) % 4
    groups = np.where(s[q] == 0, folds[u[q]], 4)
    # Stream each fold to FP16. All features within a user see prefix events only.
    tmp = folder / "matched_partial.npy"
    sink = np.lib.format.open_memmap(tmp, mode="w+", shape=(len(ids), WIDTH), dtype="e")
    for f in range(5):
        ok = (s == 0) & (folds[u] != f)
        pair = q[ok[q]]
        flow = np.zeros((n, n), "f")
        np.add.at(flow, (p[pair - 1], p[pair]), 1.)
        incid = csr_matrix((np.ones(ok.sum(), "f"), (u[ok], p[ok])), shape=(u.max()+1, n))
        incid.data[:] = 1
        co = (incid.T @ incid).toarray()
        pop = incid.sum(axis=0).A1
        hours = np.zeros((8, n), "f")
        np.add.at(hours, ((h[ok] // 3).astype(int), p[ok]), 1.)
        for lo in range(0, len(q), 15000):
            hi = min(lo+15000, len(q))
            rows = np.flatnonzero(groups[lo:hi] == f) + lo
            if not len(rows):
                continue
            st, end = a["off"][[lo, hi]]
            buf = np.empty((end - st, WIDTH), "f")
            match(rows, *(a[k] for k in "u p t h d cat same xy q".split()),
                  a["off"] - st, ids[st:end], flow, co, pop, hours, buf)
            mask = np.repeat(groups[lo:hi] == f, np.diff(a["off"][lo:hi+1]))
            block = buf[mask]
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite match features")
            sink[st:end][mask] = block
        del flow, co
        print("Memory fold", f, round(time.time()-start, 1), flush=True)
    sink.flush()
    del sink
    tmp.replace(file)


class CandidateMemory(nn.Module):
    """Residual MLP with query-conditioned feature modulation."""
    def __init__(self, dim=96):
        super().__init__()
        self.q = nn.Linear(32, 2*dim)
        self.local = nn.Linear(40, dim)
        self.similar = nn.Linear(WIDTH, dim, bias=False)
        self.diff = nn.Linear(12, dim, bias=False)
        self.balance = nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())
        self.read = nn.Sequential(nn.SiLU(), nn.Dropout(.1), nn.Linear(dim, dim//2),
                                  nn.SiLU(), nn.Linear(dim//2, 1))

    def forward(self, context, x, reliability):
        bias, gate = self.q(context[:, None]).chunk(2, -1)
        z = x[..., 40:52]
        coeff = self.balance(z[:, :1, :6]) * reliability[:, None, None]
        h = self.local(x[..., :40]) + self.similar(x[..., 52:]) + coeff * self.diff(z)
        return self.read(bias + h * (1 + .5 * torch.tanh(gate))).squeeze(-1)


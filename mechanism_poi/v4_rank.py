"""Full-catalog V3 control and V4 scoring. Fit fusion only on tuning users."""
import argparse
import hashlib
import json

import numpy as np
import torch

from departure_results import metrics, paired, values
from v2_fit import DEV, ReturnNet, mlp, scale, tensor
from v3_replay import graph
from v4_data import ROOT, V3
from v4_memory import CandidateMemory
from v4_semantic import load_portable
from v4_train import groups, load_data, tuning_users, warm_inputs


def checkpoints(city, seed):
    d = V3 / city
    mode = json.loads((d / "lock.json").read_text())["selected"][0]
    if mode not in ("base", "flat", "gated"):
        raise ValueError(mode)
    files = {k: d / f"{k}_{seed}.pt" for k in (mode, "novel", "v3")}
    files.update({k: ROOT / city / f"{k}_{seed}.pt" for k in ("memory", "portable")})
    return mode, files


def read_weight(path):
    return torch.load(path, map_location=DEV, weights_only=True)


class Frozen:
    """Use the original validation-selected V3 experts. No V3 training labels."""
    def __init__(self, folder, a, rows, mode, files):
        self.mode = mode
        p, q, s, xy, off, ids = [a[k] for k in "p q s xy off ids".split()]
        self.prior = graph(p, q, s, xy, a["u"])
        with np.load(folder / "discovery.npz") as f:
            # Every held-out row appears, even if its next POI is a revisit.
            if not np.array_equal(f["rows"], rows):
                raise ValueError("Frozen scores require all held-out rows in query order")
            self.head = tensor(f["head"].astype("int64"))
            x = f["X"]
            extra = f["extra"][rows]
        w, b, e = (read_weight(files[k]) for k in (mode, "novel", "v3"))
        g = tensor(np.column_stack([a["G"][rows], np.load(folder/"context.npy")[rows], extra]))
        self.old = ReturnNet().to(DEV).eval()
        self.old.load_state_dict(w["model"])
        gate = mlp(48, 64).to(DEV).eval()
        gate.load_state_dict(b["gate"])
        new = mlp(56, 64).to(DEV).eval()
        new.load_state_dict(e["scorer"])
        self.rlogit = gate(scale(g, b["gm"], b["gs"]))
        self.ctx = scale(g[:, :32], w["gm"], w["gs"])
        first = off[rows[0]]
        self.st = tensor(off[rows] - first)
        self.length = tensor(np.diff(off)[rows])
        self.hist = tensor(ids[first:].astype("int64"))
        raw = np.load(folder/"mem.npy", mmap_mode="r")[first:, :40]
        z = np.load(folder/"contrast.npy", mmap_mode="r")[first:]
        self.rel = tensor(z[off[rows] - first, 5].astype("f")).sqrt().view(-1, 1, 1)
        self.f = scale(tensor(np.column_stack([raw, z])), w["m"], w["s"]).half()
        hh = []
        for lo in range(0, len(x), 1024):
            xx = tensor(x[lo:lo+1024]).float()
            hh.append(new(scale(xx, e["xm"], e["xs"])).squeeze(-1) + xx[:, :, 0])
        self.h = torch.cat(hh)

    def __call__(self, i, width):
        j = torch.arange(width, device=DEV)[None]
        ok = j < self.length[i, None]
        grid = (self.st[i, None] + j).masked_fill(~ok, 0)
        loc = self.hist[grid]
        rr = torch.arange(len(i), device=DEV)
        row = rr[:, None].expand_as(ok)[ok]
        old = self.old(self.ctx[i], self.f[grid].float(), self.mode, self.rel[i])
        old = old.masked_fill(~ok, -torch.inf).log_softmax(1)
        b = torch.where(self.length[i] > 1, loc[:, 1], loc[:, 0])
        c = loc[rr, (self.length[i]-1).clamp_max(2)]
        full = (self.prior[loc[:, 0]] + .25*self.prior[b] + .12*self.prior[c]).log()
        full[row, loc[ok]] = -torch.inf
        if not torch.isfinite(full.gather(1, self.head[i])).all():
            raise ValueError("Overlapping V3 head and history")
        full.scatter_(1, self.head[i], self.h[i])
        full = full.log_softmax(1) - self.rlogit[i]
        full[row, loc[ok]] = old[ok]
        return full, old, row, loc[ok], ok


def role_mass(logp, cat, n):
    mass = logp.new_zeros((len(logp), n)).scatter_add_(1, cat.expand_as(logp), logp.exp())
    return mass.clamp_min(1e-30).log()


def choose_score(base, correction, portable, cat, blend):
    """Combine empirical memory and portable choice in one normalized catalog.

    blend = memory correction, within-role portable weight, role portable weight.
    Mixing role log-mass separately avoids crediting the same activity twice.
    """
    memory, entity, role = blend
    x = base + memory * correction
    if entity == 0 and role == 0:
        return x
    x = x.log_softmax(1)
    if role == entity:
        return torch.lerp(x, portable, entity)
    n = int(cat.max()) + 1
    h = role_mass(x, cat, n)
    p = role_mass(portable, cat, n)
    score = torch.lerp(x, portable, entity)
    # Renormalize entity probabilities within their own shared category.
    mixed = role_mass(score.log_softmax(1), cat, n)
    return score.log_softmax(1) + (torch.lerp(h, p, role) - mixed)[:, cat]


def truncated_rank(scores, y):
    return (1 + (scores > scores.gather(1, y[:, None])).sum(1)).clamp_max(21)


def grid():
    # First entry is exactly the legacy policy. All parameters are label-independent.
    return [(w, i, k) for w in (0., .5, 1.) for i,k in
            [(0.,0.), (.05,.05), (.12,.12), (.10,0.), (0.,.10)]]


@torch.no_grad()
def predict(city, seed, test=False, export=False):
    folder, a = load_data(city, test)
    mode, files = checkpoints(city, seed)
    stamp = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k,p in files.items()}
    meta = json.loads((folder/"ready.json").read_text())
    stamp["inputs"] = {k:v for k,v in meta["sha256"].items() if k != "test.csv"}
    stamp["categories"] = meta["categories"]
    lock = ROOT / city / f"policy_{seed}.json"
    if test or export:
        config = json.loads(lock.read_text())
        if config["stamp"] != stamp:
            raise ValueError("Changed model or data since validation")
        blends = [(0.,0.,0.), tuple(config["selected"])]
    else:
        blends = grid()
    q = a["q"]
    rows = np.flatnonzero(a["s"][q] > 0)
    keep = a["s"][q[rows]] == (2 if test else 1)
    use = np.flatnonzero(keep)
    query = rows[keep]
    uid = a["u"][q[query]]
    new = a["repeat"][query] < 0
    target = tensor(a["p"][q[query]])
    tune = tuning_users(uid) if not test else np.zeros(len(query), dtype=bool)
    net = CandidateMemory().to(DEV).eval()
    state = read_weight(files["memory"])
    net.load_state_dict(state["model"])
    _, forward = warm_inputs(folder, a, state)
    model, prefix = load_portable(folder, a, files["portable"])
    frozen = Frozen(folder, a, rows, mode, files)
    lengths = np.diff(a["off"])[query]
    ranks = torch.empty((len(blends), len(query)), dtype=torch.int16, device=DEV)
    if export:
        top = np.empty((len(query), 20), dtype="i")
        probability = np.empty(top.shape, dtype="f")
    # Only these small results leave device. All logits use the full catalog.
    covered = np.zeros(len(query), bool)
    global_rows = tensor(query)
    local_rows = tensor(use)
    for width, index, batch in groups(lengths, np.arange(len(query))):
        for r in index.split(min(512, batch)):
            i = global_rows[r]
            base, old, rr, poi, ok = frozen(local_rows[r], width)
            warm = forward(net, i, width).log_softmax(1)
            correction = torch.zeros_like(base)
            correction[rr, poi] = warm[ok] - old[ok]
            portable = model(*prefix(i))
            if not all(torch.isfinite(t).all() for t in (base, correction, portable)):
                raise FloatingPointError("Invalid full scores")
            for j, blend in enumerate(blends):
                scores = choose_score(base, correction, portable, model.cat, blend)
                ranks[j, r] = truncated_rank(scores, target[r]).short()
            if export:
                lp, pos = scores.log_softmax(1).topk(20, dim=1)
                top[r.cpu().numpy()] = pos.cpu().numpy()
                probability[r.cpu().numpy()] = lp.exp().cpu().numpy()
            covered[r.cpu().numpy()] = True
    if not covered.all():
        raise ValueError("Missing rows")
    ranks = ranks.cpu().numpy()
    v = values(ranks)
    if test or export:
        chosen = 1
    else:
        if not tune.any() or tune.all():
            raise ValueError("Empty validation partition")
        selection = v[:, tune].mean(1)
        chosen = int(selection[:, 3].argmax())
        config = dict(stamp=stamp, selected=blends[chosen], field="NDCG@10",
                      tuning=[dict(blend=b, metrics=metrics(v[j,tune])) for j,b in enumerate(blends)])
        lock.write_text(json.dumps(config, indent=2))
    result = dict(city=city, seed=seed, selected=blends[chosen], catalog=len(a["cat"]))
    parts = {"test": ~tune} if test else {"tuning": tune, "check": ~tune, "all_validation": np.ones_like(tune)}
    for split, mask in parts.items():
        result[split] = {}
        for section, cond in (("all",mask), ("novel",mask & new), ("revisit",mask & ~new)):
            if not cond.any():
                continue
            first, last = v[0,cond], v[chosen,cond]
            result[split][section] = dict(n=int(cond.sum()), v3=metrics(first), v4=metrics(last),
                                         paired=paired(last,first,uid[cond]))
        print(split, result[split]["all"], flush=True)
    name = "test" if test else "val"
    path = ROOT / city / f"{name}_{seed}"
    if export:
        np.savez(path.with_name(f"top20_{name}_{seed}.npz"), query=query,
                 top20=top, probability=probability)
    np.savez(path.with_suffix(".npz"), baseline=ranks[0], selected=ranks[chosen],
             query=query, uid=uid, novel=new, tune=tune)
    path.with_suffix(".json").write_text(json.dumps(result, indent=2))
    print("Selected", blends[chosen], path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city", choices=["NYC","TKY","CA"])
    parser.add_argument("--seed", type=int, default=3407, choices=[3407,12050,2026])
    parser.add_argument("--test", action="store_true", help="Only evaluate policy locked on validation")
    parser.add_argument("--export", action="store_true", help="Replay a locked policy and export Top-20")
    predict(**vars(parser.parse_args()))


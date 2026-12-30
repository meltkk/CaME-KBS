"""Fit the V4 candidate memory. Train labels and a user subset of validation only."""
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from v2_fit import tensor, DEV, stats, scale
from v4_data import ROOT, cache
from v4_memory import build_memory, CandidateMemory


def load_data(city, test=False):
    folder = cache(city, test)
    info = json.loads((folder / "ready.json").read_text())
    if (info["city"], info["include_test"]) != (city, test):
        raise ValueError("Cache mismatch")
    with np.load(folder / "data.npz") as f:
        return folder, dict(f)


def tuning_users(uid):
    # Same split after adding test events. Separate validation queries by user.
    return (np.asarray(uid, dtype=np.int64) * 2654435761 % 4294967296) % 3 != 0


def groups(length, rows, budget=55000):
    widths = [16, 32, 64, 96, 160, 256, 384, max(640, int(length.max()))]
    low = 0
    for w in widths:
        r = rows[(length[rows] > low) & (length[rows] <= w)]
        low = w
        if len(r):
            yield w, tensor(r), min(2048, max(32, budget // w))


def warm_inputs(folder, a, state=None):
    build_memory(folder, a)
    nt = int((a["s"][a["q"]] == 0).sum())
    off = a["off"]
    ctx = tensor(np.column_stack((a["G"], np.load(folder / "context.npy"))))
    arrays = [np.load(folder / f, mmap_mode="r") for f in ("mem.npy", "contrast.npy", "matched_v4.npy")]
    def block(sl):
        return np.column_stack([arrays[0][sl, :40], arrays[1][sl], arrays[2][sl]])
    rel = tensor(np.sqrt(arrays[1][off[:-1], 5].astype("f")))
    if state is None:
        mu, sd = stats(tensor(block(slice(0, off[nt], max(1, off[nt]//200000)))))
        gm, gs = stats(ctx[:nt])
        state = dict(mu=mu, sd=sd, gm=gm, gs=gs)
    # Keep bulk FP16 features on device only for small catalogs, otherwise stream.
    use_gpu = DEV == "cuda" and int(off[-1])*192 < .50*torch.cuda.mem_get_info()[0]
    raw = torch.empty((int(off[-1]), 96), device=DEV if use_gpu else "cpu", dtype=torch.float16)
    for i in range(0, int(off[-1]), 125000):
        sl = slice(i, i+125000)
        raw[sl] = scale(tensor(block(sl)), state["mu"], state["sd"]).half().to(raw.device)
    ctx = scale(ctx, state["gm"], state["gs"])
    length, st = tensor(np.diff(off)), tensor(off[:-1])
    def forward(model, rows, width):
        index = torch.arange(width, device=DEV)[None]
        valid = index < length[rows, None]
        loc = (st[rows, None]+index).masked_fill(~valid, 0)
        x = raw[loc.to(raw.device)].to(DEV).float()
        return model(ctx[rows], x, rel[rows]).masked_fill(~valid, -torch.inf)
    return state, forward


def fit_memory(city, seed, epochs):
    folder, a = load_data(city)
    start = time.monotonic()
    state, score = warm_inputs(folder, a)
    torch.manual_seed(seed)
    net = CandidateMemory().to(DEV)
    optim = torch.optim.AdamW(net.parameters(), lr=.0035, weight_decay=.003)
    q, rep = a["q"], a["repeat"]
    split = a["s"][q]
    y = tensor(rep)
    length = np.diff(a["off"])
    train = list(groups(length, np.flatnonzero((split == 0) & (rep >= 0))))
    tune = list(groups(length, np.flatnonzero((split == 1) & (rep >= 0) & tuning_users(a["u"][q]))))
    best = -1.
    for epoch in range(epochs):
        net.train()
        batches = []
        for w, index, batch in train:
            batches.extend((w, r) for r in index[torch.randperm(len(index), device=DEV)].split(batch))
        for j in torch.randperm(len(batches)).tolist():
            w, i = batches[j]
            v = score(net, i, w)
            loss = F.cross_entropy(v, y[i])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
            optim.step()
        net.eval()
        with torch.no_grad():
            rr = []
            for w, index, batch in tune:
                for i in index.split(batch):
                    v = score(net, i, w)
                    if not torch.isfinite(v.max(1).values).all():
                        raise FloatingPointError("Invalid memory logits")
                    rr.append(1 + (v > v.gather(1, y[i, None])).sum(1))
            ranks = torch.cat(rr)
            metric = float(((ranks<=10)/torch.log2(1.+ranks)).mean())
            if metric > best:
                best = metric
                state.update(epoch=epoch+1, tune=metric, model={k:v.detach().clone() for k,v in net.state_dict().items()})
        print(city, seed, "memory", epoch+1, round(metric, 6), round(time.monotonic()-start, 1), flush=True)
    path = ROOT / city / f"memory_{seed}.pt"
    torch.save(state, path)
    print(path, "selected epoch", state["epoch"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("city", choices=["NYC", "TKY", "CA"])
    parser.add_argument("--seed", type=int, default=3407, choices=[3407,12050,2026])
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    fit_memory(args.city, args.seed, args.epochs)


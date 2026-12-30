"""Train a location-ID-free choice model using catalog names as common roles."""
import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from v2_fit import DEV, tensor
from v4_data import ROOT
from v4_train import load_data, tuning_users
from v4_portable import PortableV4


def mapped_categories(folder, a, names=None):
    categories = json.loads((folder / "ready.json").read_text())["categories"]
    if names is None:
        names = sorted(set(categories))
    lookup = {v: i + 1 for i, v in enumerate(names)}
    # Unmapped names use a dedicated, mean-initialized row, never an unrelated ID.
    return np.asarray([lookup.get(c, 0) for c in categories])[a["cat"]], names


def prefix_batch(a, length):
    if length <= 0:
        raise ValueError("Need at least the observed origin")
    u, p, t, h, d, q = [tensor(a[k]) for k in ("u", "p", "t", "h", "d", "q")]
    def get(i):
        ix = q[i, None] - torch.arange(length, 0, -1, device=DEV)[None]
        pos = ix.clamp_min(0)
        # Last column is q-1, never q. Users are contiguous and chronological.
        valid = (ix >= 0) & (u[pos] == u[pos[:, -1:]])
        return p[pos].masked_fill(~valid, -1), t[pos], h[pos], d[pos]
    return get


def load_portable(folder, a, path):
    w = torch.load(path, weights_only=True, map_location=DEV)
    cat, names = mapped_categories(folder, a, w["names"])
    model = PortableV4(cat, a["xy"], dim=w["dim"], n_categories=len(names)+1, chunk=len(cat)).to(DEV)
    model.load_state_dict(w["model"])
    return model.eval(), prefix_batch(a, w["length"])


def fit(city, seed, epochs, batch, length, dim):
    folder, a = load_data(city)
    torch.manual_seed(seed)
    t0 = time.monotonic()
    cat, names = mapped_categories(folder, a)
    get = prefix_batch(a, length)
    net = PortableV4(cat, a["xy"], dim=dim, n_categories=len(names)+1, chunk=len(cat)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.003)
    q = a["q"]
    train = tensor(np.flatnonzero(a["s"][q] == 0))
    tune = tensor(np.flatnonzero((a["s"][q] == 1) & tuning_users(a["u"][q])))
    y = tensor(a["p"][q])
    best = np.inf
    for ep in range(epochs):
        net.train()
        for i in train[torch.randperm(len(train), device=DEV)].split(batch):
            # Occasionally hide all user history except the current event.
            cold = torch.rand(len(i), device=DEV) < .08
            logp, aux = net(*get(i), cold_user=cold, return_aux=True)
            loss = F.nll_loss(logp, y[i]) + .05*aux["prior_loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        net.eval()
        with torch.no_grad():
            score = sum(F.nll_loss(net(*get(i)), y[i], reduction="sum") for i in tune.split(batch))
            val = float(score) / len(tune)
            if not np.isfinite(val):
                raise FloatingPointError("Nonfinite portable validation loss")
            if val < best:
                best = val
                weights = {k:v.detach().clone() for k,v in net.state_dict().items()}
                for key in ("semantic.weight", "choice", "activity.weight",
                            "before_cat.weight", "before_cat.bias"):
                    weights[key][0] = weights[key][1:].mean(0)
                state = dict(model=weights, epoch=ep+1, nll=best, names=names, dim=dim, length=length)
        print(city, seed, "portable", ep+1, round(val, 5), round(time.monotonic()-t0, 1), flush=True)
    path = ROOT / city / f"portable_{seed}.pt"
    torch.save(state, path)
    print(path, "selected epoch", state["epoch"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("city", choices=["NYC", "TKY", "CA"])
    cli.add_argument("--seed", type=int, default=3407, choices=[3407,12050,2026])
    cli.add_argument("--epochs", type=int, default=4)
    cli.add_argument("--batch", type=int, default=512)
    cli.add_argument("--length", type=int, default=16)
    cli.add_argument("--dim", type=int, default=96)
    args = cli.parse_args()
    if min(args.epochs, args.batch, args.length) < 1:
        cli.error("epochs, batch, and length must be positive")
    fit(**vars(args))


"""Independently reconstruct NYC held-out groups and metrics from exported Top-20.

Run after all three frozen exports have been written. No model imports, saved
ranks or cached repeat labels are used. --self-test never loads benchmark files.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DATA = Path("runs/departure_v4/NYC/through_test/data.npz")
OUTPUT = Path("runs/departure_v51/NYC")
SEEDS = (3407, 12050, 2026)
MODELS = ("v4", "v5", "v51")
METRICS = ("HR@1", "HR@10", "HR@20", "NDCG@10", "NDCG@20")
BOOTSTRAP_SEED = 5102026
DRAWS = 4000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def integer(x, shape, label):
    require(x.shape == shape and x.dtype.kind in "iu", f"Expected integer {label} of shape {shape}")
    return x.astype(np.int64, copy=False)


def reconstruct(data):
    """Recreate the trajectory query list and compute event lags without target leakage."""
    n = len(data["p"])
    p, user, split = [integer(data[k], (n,), k) for k in ("p", "u", "s")]
    query = integer(data["q"], (len(data["q"]),), "q")
    time = data["t"]
    same = data["same"]
    size = len(data["cat"])
    require(time.shape == same.shape == (n,) and np.isfinite(time).all(), "Invalid event fields")
    require(n > 1 and (user >= 0).all() and (np.diff(user) >= 0).all(), "Users are not in canonical blocks")
    require((p >= 0).all() and (p < size).all(), "Target outside training catalog")
    require(np.isin(split, [0, 1, 2]).all(), "Bad split label")
    require(np.isin(same, [False, True]).all(), "Bad trajectory flag")
    same_user = user[1:] == user[:-1]
    require(not same[0] and not (same[1:] & ~same_user).any(), "Trajectory crosses a user boundary")
    require((np.diff(time)[same_user] >= 0).all(), "Time inversion within a user")
    require((np.diff(split)[same_user] >= 0).all(), "Split order inversion within a user")
    valid = np.r_[False, same_user & same[1:].astype(bool) & (split[1:] == split[:-1])]
    by_split = [np.flatnonzero(valid & (split == i)) for i in range(3)]
    require(np.array_equal(query, np.concatenate(by_split)), "Unexpected query order or membership")
    index = np.flatnonzero(split[query] == 2)
    targets = query[index]
    require(len(targets) > 0, "No test queries")

    # Process all events, including session starts and held-out events. Only
    # previous visits in the same user's visible prefix enter the label.
    group = np.empty(len(targets), dtype=np.int8)
    last = {}
    row = 0
    for j, place in enumerate(p):
        if j and user[j] != user[j-1]:
            last.clear()
        if row < len(targets) and j == targets[row]:
            previous = last.get(place)
            group[row] = 2 if previous is None else int(j - previous > 16)
            row += 1
        last[place] = j
    require(row == len(targets), "Incomplete event scan")
    return dict(query=index, target=p[targets], uid=user[targets], group=group,
                catalog=size, tied_times=int((time[targets] == time[targets-1]).sum()))


def ranks_from_top(items, truth, name):
    y = truth["target"]
    x = integer(items, (len(y), 20), name)
    require((x >= 0).all() and (x < truth["catalog"]).all(), f"{name} has invalid POI IDs")
    require((np.diff(np.sort(x, axis=1), axis=1) > 0).all(), f"Duplicate POIs in {name}")
    # List order defines the tie break. Misses receive the truncation rank 21.
    where = np.full(len(y), 21, dtype=np.int16)
    rows, col = np.nonzero(x == y[:, None])
    where[rows] = col + 1
    return where


def inspect_export(export, truth):
    n = len(truth["target"])
    for key in ("query", "group", "uid", "target"):
        if key in ("query", "group") or key in export:
            value = integer(export[key], (n,), key)
            require(np.array_equal(value, truth[key]), f"Mismatched {key}")
    return {m: ranks_from_top(export[m], truth, m) for m in MODELS}


def values(rank):
    reward = 1.0 / np.log2(rank.astype(np.float64) + 1.0)
    return 100 * np.stack([rank <= 1, rank <= 10, rank <= 20,
                           (rank <= 10) * reward, (rank <= 20) * reward], axis=-1)


def metrics(array):
    return dict(zip(METRICS, np.mean(array, axis=0).tolist()))


def bootstrap(user, diff, rng, draws=DRAWS):
    """Resample users with replacement; keep every query of each sampled user."""
    _, group = np.unique(user, return_inverse=True)
    counts = np.bincount(group)
    users = len(counts)
    totals = np.zeros((users, len(METRICS)))
    np.add.at(totals, group, diff)
    samples = np.empty((draws, len(METRICS)))
    for begin in range(0, draws, 96):
        idx = rng.integers(0, users, size=(min(draws-begin, 96), users))
        samples[begin:begin+len(idx)] = totals[idx].sum(axis=1) / counts[idx].sum(axis=1)[:, None]
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    return dict(zip(METRICS, np.stack([diff.mean(0), lo, hi], axis=1).tolist()))


def summarize(truth, rank_sets, draws=DRAWS):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    group = truth["group"]
    result = dict(city="NYC", split="test", seeds=SEEDS, catalog=truth["catalog"],
                  time_ties=truth["tied_times"], window_events=16, bootstrap_draws=draws,
                  bootstrap_seed=BOOTSTRAP_SEED,
                  interval="95% paired user-cluster percentile bootstrap. Average seeds per query first. "
                           "Resample represented users in each group, retain query weighting.",
                  delta_definition="V5.1 minus V4, percentage points [estimate, lower, upper]",
                  ranking="Top-20 list order, misses=21")
    ranks = {m: np.stack([r[m] for r in rank_sets]) for m in MODELS}
    for label, mask in (("all", group >= 0), ("recent", group == 0), ("long", group == 1),
                        ("new", group == 2), ("revisit", group != 2)):
        require(mask.any(), f"Empty test group {label}")
        uid = truth["uid"][mask]
        scores = {m: values(ranks[m][:, mask]) for m in MODELS}
        means = {m: scores[m].mean(0) for m in MODELS}
        info = dict(n=int(mask.sum()), users=int(np.unique(uid).size))
        info.update({m: metrics(means[m]) for m in MODELS})
        info["delta"] = bootstrap(uid, means["v51"] - means["v4"], rng, draws)
        info["per_seed_delta"] = [metrics(row) for row in scores["v51"] - scores["v4"]]
        info["top1_hits_by_seed"] = {m: (ranks[m][:, mask] == 1).sum(1).tolist() for m in MODELS}
        result[label] = info
    return result


def main():
    with np.load(DATA, allow_pickle=False) as raw:
        truth = reconstruct(raw)
    require(truth["catalog"] == 5069 and len(truth["query"]) == 10309, "Unexpected NYC protocol")
    paths = [OUTPUT / f"test_{seed}.npz" for seed in SEEDS]
    rank_sets = []
    for path in paths:
        with np.load(path, allow_pickle=False) as export:
            rank_sets.append(inspect_export(export, truth))
    result = summarize(truth, rank_sets)
    result["sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in [DATA] + paths}
    dest = OUTPUT / "verified.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    for k in ("all", "recent", "long", "new", "revisit"):
        print(k, result[k]["n"], "NDCG@10 difference", result[k]["delta"]["NDCG@10"])
    print(dest)


def self_test():
    # Same-user gaps of 16 and 17 events, a session restart, equal timestamps
    # and a different user visiting an ID seen by the previous user.
    p = np.r_[np.arange(17), 1, 2, 0, 19, 19, 20, 1]
    n = len(p)
    same = np.ones(n, dtype=bool)
    same[[0, 16, 22]] = False
    u = (np.arange(n) >= 22).astype(int)
    s = np.where(np.arange(n) >= 16, 2, 0)
    q = np.flatnonzero(same)
    data = dict(u=u, p=p, s=s, same=same, t=np.arange(n)//2, q=q, cat=np.arange(25))
    truth = reconstruct(data)
    require(truth["group"].tolist() == [0,0,1,2,0,2], "Wrong prefix group")
    size = len(truth["target"])
    x = np.tile(np.arange(20), (size,1))
    pred = dict(query=truth["query"], group=truth["group"], v4=x, v5=x, v51=x)
    checked = inspect_export(pred, truth)
    require(checked["v4"].tolist() == [2,3,1,20,20,2], "Bad list position")
    result = summarize(truth, [checked] * 3, draws=128)
    require(result["all"]["delta"]["NDCG@10"] == [0.,0.,0.], "Nonzero null contrast")
    require(np.isclose(result["all"]["v4"]["HR@1"], 100/6), "Bad HR")
    require(np.isclose(result["long"]["v51"]["NDCG@10"], 100), "Bad discount")
    for altered in [dict(pred, v51=x*0), dict(pred, query=truth["query"][::-1]),
                    dict(pred, group=truth["group"]+1), dict(pred, v4=x+25)]:
        try:
            inspect_export(altered, truth)
        except ValueError:
            continue
        raise AssertionError("Corrupt export was accepted")
    print("Synthetic verification checks passed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--self-test", action="store_true")
    if cli.parse_args().self_test:
        self_test()
    else:
        main()

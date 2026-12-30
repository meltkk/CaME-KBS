"""Verify frozen NYC V6/control and historical V4/V5/V5.1 Top-20 exports offline.

Run from the project root after all seeds have finished. --self-test uses
synthetic trajectories and rankings only, without reading or writing run files.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import age_diagnostics as age, v51_verify as verify
else:
    import age_diagnostics as age
    import v51_verify as verify


OUTPUT = Path("runs/departure_v6/NYC")
MODELS = (*verify.MODELS, "control", "v6")
REFERENCES = MODELS[:-1]
TYPES = ("recent", "long", "new")
FIELDS = ("query", "uid", "target", "group")


def inspect_pair(old, current, truth):
    """Align both runs to the independently reconstructed canonical query order."""
    n = len(truth["query"])
    ranks = verify.inspect_export(old, truth)
    for key in FIELDS:
        field = verify.integer(current[key], (n,), key)
        verify.require(np.array_equal(field, truth[key]), f"V6 mismatched {key}")
    for model in ("control", "v6"):
        ranks[model] = verify.ranks_from_top(current[model], truth, model)
    top = np.stack([old[m][:, :10] for m in verify.MODELS] +
                   [current[m][:, :10] for m in ("control", "v6")], axis=1)
    return ranks, top.astype(np.int64, copy=False)


def exposure(slot_type, hits, group):
    """Top-10 slots pooled over all seeds and the selected test queries."""
    result = {}
    for mi, model in enumerate(MODELS):
        out = {}
        for g, name in enumerate(TYPES):
            chosen = slot_type[:, :, mi] == g
            count = chosen.sum(axis=(0, 2))
            hit = (chosen & hits[:, :, mi]).sum(axis=(0, 2))
            eligible = int((group == g).sum())
            out[name] = dict(
                slots_per_list=float(count.mean() / len(group)),
                lists_with_group_pct=float(100 * chosen.any(axis=2).mean()),
                hits_per_100_slots=float(100 * hit.sum() / count.sum()) if count.sum() else None,
                hits_per_100_queries=float(100 * hit.mean() / len(group)),
                target_group_hr10_pct=float(100 * hit.mean() / eligible) if eligible else None,
                slots_by_seed=count.tolist(), hits_by_seed=hit.tolist(),
            )
        verify.require(np.isclose(sum(r["slots_per_list"] for r in out.values()), 10),
                       f"{model} Top-10 allocation mismatch")
        result[model] = out
    return result


def summarize(data, truth, pairs, draws=verify.DRAWS):
    verify.require(len(pairs) == len(verify.SEEDS), "Missing export pairs")
    ranks = {m: np.stack([rank[m] for rank, _ in pairs]) for m in MODELS}
    top = np.stack([items for _, items in pairs], axis=1)
    lag, target_age, origin_age, slot_type = age.replay(data, truth, top)
    hits = top == truth["target"][:, None, None, None]
    group = truth["group"]
    verify.require(np.all(~hits | (slot_type == group[:, None, None, None])),
                   "A hit was assigned to the wrong prefix group")
    at30 = target_age >= 30 * 24 - 1e-8
    masks = dict(all=group >= 0, recent=group == 0, long=group == 1, new=group == 2,
                 revisit=lag > 0, target_ge30d=at30,
                 target_ge30d_lag_gt16=at30 & (lag > 16),
                 origin_ge30d=origin_age >= 30 * 24 - 1e-8)
    result = dict(
        city="NYC", split="test", seeds=verify.SEEDS, catalog=truth["catalog"],
        time_ties=truth["tied_times"], models=MODELS, window_events=16,
        ranking="Ordered Top-20, misses rank 21. All metrics on a 0-100 scale.",
        groups="Recent, long and new use the previous 16 events, earlier prefix only, "
               "and absent from the user prefix, respectively. Age strata overlap. "
               "Target and origin use t[q] and t[q-1] minus the previous visit to the target. "
               "Age labels are retrospective diagnostics, in elapsed 24-hour days.",
        slot_definition="Top-10 by query stratum, then model and slot type. "
                        "Hits per 100 slots pools all seeds. Target-group HR@10 uses only "
                        "queries whose target has that type. Undefined ratios are null.",
        bootstrap_draws=draws, bootstrap_seed=verify.BOOTSTRAP_SEED,
        delta_definition="V6 minus each reference in percentage points [estimate, 2.5%, 97.5%].",
        interval="Paired user-cluster percentile bootstrap, averaging seeds per query first. "
                 "Within each stratum resample represented users with all their queries, "
                 "using identical user draws across references. Marginal 95% intervals.",
    )
    for i, (label, mask) in enumerate(masks.items()):
        users = truth["uid"][mask]
        info = dict(n=len(users), users=int(np.unique(users).size))
        result[label] = info
        if not len(users):
            continue
        scores = {m: verify.values(ranks[m][:, mask]) for m in MODELS}
        mean = {m: s.mean(axis=0) for m, s in scores.items()}
        info.update({m: verify.metrics(mean[m]) for m in MODELS})
        info["delta"], info["per_seed_delta"] = {}, {}
        for ref in REFERENCES:
            rng = np.random.default_rng([verify.BOOTSTRAP_SEED, i])
            info["delta"][ref] = verify.bootstrap(users, mean["v6"] - mean[ref], rng, draws)
            info["per_seed_delta"][ref] = [verify.metrics(s) for s in scores["v6"] - scores[ref]]
        info["top1_hits_by_seed"] = {m: (ranks[m][:, mask] == 1).sum(1).tolist() for m in MODELS}
        info["top10"] = exposure(slot_type[mask], hits[mask], group[mask])
        for m in MODELS:
            attributed = sum(r["hits_per_100_queries"] for r in info["top10"][m].values())
            verify.require(np.isclose(attributed, info[m]["HR@10"]), f"{m} hit counts disagree")
    return result


def main():
    paths = [verify.DATA]
    pairs = []
    with np.load(verify.DATA, allow_pickle=False) as data:
        truth = verify.reconstruct(data)
        verify.require(truth["catalog"] == 5069 and len(truth["query"]) == 10309,
                       "Unexpected NYC protocol")
        for seed in verify.SEEDS:
            old = verify.OUTPUT / f"test_{seed}.npz"
            current = OUTPUT / f"test_{seed}.npz"
            with np.load(old, allow_pickle=False) as a, np.load(current, allow_pickle=False) as b:
                pairs.append(inspect_pair(a, b, truth))
            paths.extend([old, current])
        result = summarize(data, truth, pairs)
    result["sha256"] = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    dest = OUTPUT / "verified.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    for label, info in result.items():
        if isinstance(info, dict) and "delta" in info:
            print(label, info["n"], "NDCG@10 delta", {m: info["delta"][m]["NDCG@10"] for m in REFERENCES})
    print(dest)


def self_test():
    p = np.r_[np.arange(17), 1, 2, 0, 19, 19, 20, 1]
    j = np.arange(len(p))
    same = ~np.isin(j, [0, 16, 22])
    data = dict(p=p, u=(j >= 22).astype(int), s=np.where(j >= 16, 2, 0), same=same,
                t=j * 48., q=np.flatnonzero(same), cat=np.arange(25))
    truth = verify.reconstruct(data)
    verify.require(truth["group"].tolist() == [0, 0, 1, 2, 0, 2], "Wrong groups")
    fields = {k: truth[k] for k in FIELDS}
    x = np.tile(np.arange(20), (6, 1))
    y = x.copy()
    y[3, [0, 19]] = y[3, [19, 0]]
    old = dict(fields, v4=x, v5=x, v51=x)
    current = dict(fields, control=x, v6=y)
    null_pair = inspect_pair(old, dict(current, v6=x), truth)
    alt_pair = inspect_pair(old, current, truth)
    out = summarize(data, truth, [null_pair, alt_pair, alt_pair], draws=128)
    json.dumps(out, allow_nan=False)
    verify.require(out["target_ge30d"]["n"] == 3 and out["target_ge30d_lag_gt16"]["n"] == 1,
                   "Wrong age labels")
    verify.require(out["long"]["delta"]["control"]["HR@1"] == [0., 0., 0.], "Bad null interval")
    verify.require(np.isclose(out["new"]["delta"]["v51"]["HR@10"][0], 100/3), "Bad seed weighting")
    verify.require(out["all"]["top10"]["v6"]["new"]["hits_by_seed"] == [1, 2, 2],
                   "New slot hits disagree")
    verify.require(out["all"]["delta"]["v4"] == out["all"]["delta"]["control"],
                   "Resamples differ across comparisons")
    for bad in [dict(current, control=x*0), dict(current, target=fields["target"][::-1]),
                dict(current, query=fields["query"][::-1]), dict(current, v6=y+25)]:
        try:
            inspect_pair(old, bad, truth)
        except ValueError:
            continue
        raise AssertionError("Corrupt export accepted")
    print("Synthetic V6 paired verification checks passed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--self-test", action="store_true")
    if cli.parse_args().self_test:
        self_test()
    else:
        main()

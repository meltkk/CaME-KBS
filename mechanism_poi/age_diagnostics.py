"""Supplementary NYC age and Top-10 exposure audit. Reads only frozen outputs."""
import json
import numpy as np

if __package__:
    from . import v51_verify as verify
else:
    import v51_verify as verify


def replay(data, truth, top):
    """Use all earlier events in the same user's prefix, across sessions."""
    p, u, hours = data["p"], data["u"], data["t"]
    targets = data["q"][truth["query"]]
    n = len(targets)
    lag = np.full(n, -1, dtype=np.int64)
    target_age = np.full(n, np.nan)
    origin_age = np.full(n, np.nan)
    # top[query, seed, model, slot]
    slot_type = np.empty(top.shape, dtype=np.int8)
    last = np.full(truth["catalog"], -1, dtype=np.int64)
    row = 0
    for j, place in enumerate(p):
        if j and u[j] != u[j-1]:
            last.fill(-1)
        if row < n and j == targets[row]:
            prev = last[place]
            if prev >= 0:
                lag[row] = j - prev
                target_age[row] = hours[j] - hours[prev]
                origin_age[row] = hours[j-1] - hours[prev]
            prior = last[top[row]]
            slot_type[row] = np.where(prior < 0, 2, j - prior > 16)
            row += 1
        last[place] = j
    verify.require(row == n, "Missing queries in replay")
    verify.require(np.array_equal(np.where(lag < 0, 2, lag > 16), truth["group"]),
                   "Lag and reference group disagree")
    known = lag > 0
    verify.require(np.all(origin_age[known] >= 0) and np.all(target_age[known] >= origin_age[known]),
                   "Inconsistent prefix age")
    return lag, target_age, origin_age, slot_type


def exposure(top, slot_type, truth):
    hits = top == truth["target"][:, None, None, None]
    verify.require(np.all(~hits | (slot_type == truth["group"][:, None, None, None])),
                   "Slot group mismatch on a hit")
    out = {}
    for mi, model in enumerate(verify.MODELS):
        out[model] = {}
        for g, name in enumerate(("recent", "long", "new")):
            chosen = slot_type[:, :, mi, :] == g
            count = chosen.sum(axis=(0, 2))
            hit = (chosen & hits[:, :, mi, :]).sum(axis=(0, 2))
            eligible = int((truth["group"] == g).sum())
            out[model][name] = dict(
                slots_per_list=float(count.mean()/len(top)),
                lists_with_group_pct=float(100*chosen.any(axis=2).mean()),
                hits_per_100_slots=float(100*hit.sum()/count.sum()) if count.sum() else None,
                hits_per_100_queries=float(100*hit.mean()/len(top)),
                target_group_hr10_pct=float(100*hit.mean()/eligible) if eligible else None,
                slots_by_seed=count.tolist(), hits_by_seed=hit.tolist(),
            )
        verify.require(np.isclose(sum(v["slots_per_list"] for v in out[model].values()), 10.),
                       "Top-10 slot counts do not add up")
    return out


def strata(lag, target_age, origin_age, truth, ranks, draws=verify.DRAWS):
    rng = np.random.default_rng(verify.BOOTSTRAP_SEED)
    # Roundoff allowance under one millisecond for subtraction of clock hours.
    at7 = target_age >= 7*24 - 1e-8
    at30 = target_age >= 30*24 - 1e-8
    origin30 = origin_age >= 30*24 - 1e-8
    masks = {"target_ge7d": at7, "target_ge30d": at30,
             "target_ge30d_lag_gt16": at30 & (lag > 16), "origin_ge30d": origin30}
    out = {}
    for name, mask in masks.items():
        users = truth["uid"][mask]
        info = dict(n=int(mask.sum()), users=int(len(np.unique(users))))
        if mask.any():
            score = {m: verify.values(ranks[m][:, mask]) for m in verify.MODELS}
            mean = {m: s.mean(axis=0) for m,s in score.items()}
            info.update({m: verify.metrics(v) for m,v in mean.items()})
            info["delta"] = verify.bootstrap(users, mean["v51"]-mean["v4"], rng, draws)
            info["per_seed_delta"] = [verify.metrics(s) for s in score["v51"]-score["v4"]]
            info["median_lag_events"] = float(np.median(lag[mask]))
            info["median_age_at_target_days"] = float(np.median(target_age[mask])/24)
            info["median_age_at_origin_days"] = float(np.median(origin_age[mask])/24)
        out[name] = info
    return out


def main():
    with np.load(verify.DATA, allow_pickle=False) as data:
        truth = verify.reconstruct(data)
        verify.require(truth["catalog"] == 5069 and len(truth["query"]) == 10309, "Unexpected NYC protocol")
        ranks_by_seed, lists = [], []
        for seed in verify.SEEDS:
            with np.load(verify.OUTPUT / f"test_{seed}.npz", allow_pickle=False) as export:
                ranks_by_seed.append(verify.inspect_export(export, truth))
                lists.append(np.stack([export[m][:,:10] for m in verify.MODELS], axis=1))
        top = np.stack(lists, axis=1)
        lag, target_age, origin_age, category = replay(data, truth, top)
    ranks = {m: np.stack([r[m] for r in ranks_by_seed]) for m in verify.MODELS}
    result = dict(city="NYC", split="test", seeds=verify.SEEDS,
                  n=len(lag), repeat_n=int((lag > 0).sum()),
                  age_definition="Hours elapsed in cached t / 24. Last earlier same-user visit to the target. "
                                 "Target clock uses t[q], origin clock uses t[q-1]. Exclude first visits. "
                                 "Overlapping strata, diagnostic only.",
                  slot_definition="All test queries and seeds. Recent = last seen 1 to 16 events back. "
                                  "Long = last seen more than 16 events back. New = absent from prefix. "
                                  "Per 100 slots pools all seeds. Target-group HR conditions on the target type.",
                  bootstrap_draws=verify.DRAWS, bootstrap_seed=verify.BOOTSTRAP_SEED,
                  interval="V5.1 minus V4 in pp [estimate, 2.5%, 97.5%]. Paired percentile bootstrap "
                           "of represented users, query weighting after averaging the three seeds.",
                  top10=exposure(top, category, truth))
    result.update(strata(lag, target_age, origin_age, truth, ranks))
    dst = verify.OUTPUT / "age.json"
    dst.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(dst)
    for k, info in result.items():
        if isinstance(info, dict) and "delta" in info:
            print(k, info["n"], info["delta"]["NDCG@10"])


if __name__ == "__main__":
    main()

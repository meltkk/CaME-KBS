"""Side experiments for the KBS fill-in. Does not write frozen run directories."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BLS = Path(__file__).resolve().parents[2]
OUT = BLS / "runs" / "kbs_fill"
SEEDS = (3407, 12050, 2026)
POLICY = (0.50, 0.55, 0.12, 0.55, 0.0)
FIELDS = ("HR@1", "HR@10", "HR@20", "NDCG@10", "NDCG@20")


def values(rank):
    r = np.asarray(rank)
    return np.stack(
        [r <= 1, r <= 10, r <= 20, (r <= 10) / np.log2(1.0 + r), (r <= 20) / np.log2(1.0 + r)],
        axis=-1,
    ) * 100


def rank_np(pred, target):
    hit = pred == target[:, None]
    return np.where(hit.any(1), hit.argmax(1) + 1, 21)


def interval(uid, v, draws=4000):
    _, pos = np.unique(uid, return_inverse=True)
    n = np.bincount(pos)
    sums = np.zeros((len(n), v.shape[1]))
    np.add.at(sums, pos, v)
    rng = np.random.default_rng(7367)
    q = []
    for i in range(0, draws, 200):
        ix = rng.integers(len(n), size=(200, len(n)))
        freq = np.zeros((len(ix), len(n)), dtype="f")
        np.add.at(freq, (np.arange(len(ix))[:, None], ix), 1)
        q.append((freq @ sums) / (freq @ n)[:, None])
    return np.percentile(np.concatenate(q), [2.5, 97.5], axis=0)


def setup(city):
    if city == "CA":
        root = BLS / "runs" / "official_ca"
        os.environ["RECAP_ROOT"] = str(root)
        sys.path[:0] = [str(root / "runs" / "cross" / "CA"), str(root / "mechanism_poi")]
    elif city == "TKY":
        root = BLS
        sys.path[:0] = [str(root / "runs" / "cross" / "TKY"), str(root / "mechanism_poi")]
    else:
        root = BLS
        sys.path[:0] = [str(root / "mechanism_poi")]
    os.chdir(root)
    return root


def bind_city(city, root):
    import v6
    if city == "NYC":
        v6.V5 = root / "runs" / "departure_v5"
    elif city == "TKY":
        v6.V5 = root / "runs" / "cross" / "TKY"
    else:
        v6.V5 = root / "runs" / "cross" / "CA"


def frozen_paths(city, root):
    if city == "NYC":
        intent = root / "runs" / "departure_v7" / "NYC"
        expert = intent / "explore"
        preds = {s: intent / f"test_{s}.npz" for s in SEEDS}
    elif city == "TKY":
        intent = root / "runs" / "departure_v7" / "TKY"
        expert = intent / "explore"
        home = root / "runs" / "cross" / "TKY"
        preds = {3407: home / "predictions.npz", 12050: home / "predictions_12050.npz", 2026: home / "predictions_2026.npz"}
    else:
        intent = root / "runs" / "departure_v7" / "CA"
        expert = intent / "explore"
        home = root / "runs" / "cross" / "CA"
        preds = {3407: home / "predictions.npz", 12050: home / "predictions_12050.npz", 2026: home / "predictions_2026.npz"}
    return intent, expert, preds


def guard(path):
    path = Path(path).resolve()
    if OUT.resolve() not in path.parents and path != OUT.resolve():
        raise RuntimeError(f"refusing to write outside kbs_fill: {path}")
    return path


class ZeroSurprise(nn.Module):
    pass


def build_controls(intent_mod):
    D = intent_mod.D

    class Zero(intent_mod.Intent):
        def encode(self, token, cat, valid, obs):
            x = self.event(torch.cat([token, self.role(cat)], -1)) * valid[..., None]
            seq, _ = self.seq(x[:, :-1])
            prior = self.pre(seq[:, -1])
            prediction = self.expected(prior)
            surprise = prediction.new_zeros((len(prior), 4))
            update = torch.cat((prior, x[:, -1], surprise), 1)
            gate = torch.sigmoid(self.mix(update))
            posterior = self.post(prior + gate * self.change(update))
            states = torch.stack([prior, posterior])
            return states, self.forecast(states), prediction, seq, gate

    class OneHot(intent_mod.Intent):
        def __init__(self, ncat):
            super().__init__(ncat)
            width = 2 * D + ncat + 14
            self.mix = nn.Linear(width, D)
            self.change = nn.Sequential(nn.Linear(width, D), nn.SiLU(), nn.Linear(D, D))

        def encode(self, token, cat, valid, obs):
            x = self.event(torch.cat([token, self.role(cat)], -1)) * valid[..., None]
            seq, _ = self.seq(x[:, :-1])
            prior = self.pre(seq[:, -1])
            prediction = self.expected(prior)
            parts = []
            for piece, lab in zip(self.pieces(prediction), obs):
                lab = lab.long()
                if int(lab.min()) < 0 or int(lab.max()) >= piece.size(-1):
                    raise ValueError("observed class outside the forecast support")
                parts.append(F.one_hot(lab, piece.size(-1)).to(prior.dtype))
            update = torch.cat((prior, x[:, -1], torch.cat(parts, 1)), 1)
            gate = torch.sigmoid(self.mix(update))
            posterior = self.post(prior + gate * self.change(update))
            states = torch.stack([prior, posterior])
            return states, self.forecast(states), prediction, seq, gate

    class RandomInnov(intent_mod.Intent):
        stream_seed = 0

        def __init__(self, ncat):
            super().__init__(ncat)
            self.noise = torch.Generator(device="cuda")
            self.noise.manual_seed(int(self.stream_seed))

        def encode(self, token, cat, valid, obs):
            x = self.event(torch.cat([token, self.role(cat)], -1)) * valid[..., None]
            seq, _ = self.seq(x[:, :-1])
            prior = self.pre(seq[:, -1])
            prediction = self.expected(prior)
            surprise = torch.rand((len(prior), 4), device=prior.device, generator=self.noise) * 8
            update = torch.cat((prior, x[:, -1], surprise.detach()), 1)
            gate = torch.sigmoid(self.mix(update))
            posterior = self.post(prior + gate * self.change(update))
            states = torch.stack([prior, posterior])
            return states, self.forecast(states), prediction, seq, gate

    return {"zero": Zero, "onehot": OneHot, "random": RandomInnov}


def score_seed(city, folder, a, seed, expert, policy, test=True):
    import v7
    rows = np.flatnonzero(a["s"][a["q"]] > 0)
    take = np.flatnonzero(a["s"][a["q"][rows]] == (2 if test else 1))
    if city != "NYC":
        expert = expert.cpu()
    configs = [tuple(policy)] if test else v7.GRID
    out, aux = v7.seed_run(folder, a, seed, rows, take, expert, test, configs)
    return out, aux, rows, take


def summarize_runs(outputs, key="v7"):
    mats = [values(rank_np(o[key], o["target"])) for o in outputs]
    mean = np.mean(mats, axis=0)
    group = outputs[0]["group"]
    masks = {"all": group >= 0, "new": group == 2}
    return {name: dict(zip(FIELDS, mean[mask].mean(0).tolist())) for name, mask in masks.items()}


def paired_against(full, other):
    uid = full[0]["uid"]
    group = full[0]["group"]
    report = {}
    for label, mask in (("all", group >= 0), ("new", group == 2)):
        delta = []
        for a, b in zip(full, other):
            da = values(rank_np(a["v7"], a["target"]))
            db = values(rank_np(b["v7"], b["target"]))
            delta.append(da - db)
        mean_delta = np.mean(delta, axis=0)
        point = mean_delta[mask].mean(0)
        ci = interval(uid[mask], mean_delta[mask])
        report[label] = {
            field: {"diff": float(point[i]), "ci": [float(ci[0, i]), float(ci[1, i])]}
            for i, field in enumerate(FIELDS)
        }
    return report


def load_frozen(path):
    with np.load(path) as z:
        return {k: z[k] for k in ("query", "uid", "group", "target", "v7")}


def reproduce(city, root, side):
    import v7
    import v7_explore as exp
    import v7_intent as intent
    from v4_train import load_data

    bind_city(city, root)
    intent.Intent = intent.Intent if not hasattr(intent, "_base_intent") else intent._base_intent
    if not hasattr(intent, "_base_intent"):
        intent._base_intent = intent.Intent
    intent.Intent = intent._base_intent
    intent_dir, expert_dir, preds = frozen_paths(city, root)
    intent.OUT = intent_dir
    exp.OUT = expert_dir
    folder, a = load_data(city, True)
    rows = np.flatnonzero(a["s"][a["q"]] > 0)
    take = np.flatnonzero(a["s"][a["q"][rows]] == 2)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    expert = exp.scores(folder, a, rows[take], 3407)
    outputs = []
    for seed in SEEDS:
        out, _, _, _ = score_seed(city, folder, a, seed, expert, POLICY, True)
        ref = load_frozen(preds[seed])
        for key in ("query", "uid", "group", "target"):
            if not np.array_equal(out[key], ref[key]):
                raise RuntimeError(f"{city} {seed} {key} differs from the frozen record")
        same = np.array_equal(out["v7"], ref["v7"])
        ndcg = float(values(rank_np(out["v7"], out["target"]))[:, 3].mean())
        ref_ndcg = float(values(rank_np(ref["v7"], ref["target"]))[:, 3].mean())
        print(city, "reproduce", seed, "exact", same, "ndcg", round(ndcg, 5), round(ref_ndcg, 5), flush=True)
        if abs(ndcg - ref_ndcg) > 1e-4:
            raise RuntimeError(f"{city} seed {seed} did not reproduce frozen NDCG@10")
        outputs.append(out)
    summary = summarize_runs(outputs)
    record = {
        "city": city,
        "exact_ranks": True,
        "seconds": time.monotonic() - start,
        "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "summary": summary,
    }
    guard(side / "reproduce.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    print(city, "reproduce summary", summary["all"], flush=True)
    del expert
    torch.cuda.empty_cache()
    return outputs


def train_ablation(city, side, name, cls, intent_dir):
    import v7_intent as intent

    dest = guard(side / "ablation" / name)
    dest.mkdir(parents=True, exist_ok=True)
    if all((dest / f"intent_{s}.pt").is_file() for s in SEEDS):
        print(city, name, "checkpoints present", flush=True)
        return dest
    intent.OUT = dest
    intent.Intent = cls
    real_seed = torch.manual_seed
    if name == "random":
        def hooked(seed):
            cls.stream_seed = int(seed)
            return real_seed(seed)
        torch.manual_seed = hooked
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    try:
        intent.train(SEEDS)
    finally:
        torch.manual_seed = real_seed
    meta = {
        "city": city,
        "control": name,
        "seconds": time.monotonic() - start,
        "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "frozen_intent": str(intent_dir),
    }
    (dest / "train.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(city, name, "trained", meta["seconds"], flush=True)
    return dest


def eval_ablation(city, root, side, name, cls, full):
    import v7_explore as exp
    import v7_intent as intent
    from v4_train import load_data

    bind_city(city, root)
    _, expert_dir, _ = frozen_paths(city, root)
    dest = side / "ablation" / name
    intent.OUT = dest
    intent.Intent = cls
    if name == "random":
        cls.stream_seed = 0
    exp.OUT = expert_dir
    folder, a = load_data(city, True)
    rows = np.flatnonzero(a["s"][a["q"]] > 0)
    take = np.flatnonzero(a["s"][a["q"][rows]] == 2)
    expert = exp.scores(folder, a, rows[take], 3407)
    outputs = []
    for seed in SEEDS:
        if name == "random":
            cls.stream_seed = seed
        out, _, _, _ = score_seed(city, folder, a, seed, expert, POLICY, True)
        np.savez(guard(dest / f"test_{seed}.npz"), query=out["query"], uid=out["uid"], group=out["group"],
                 target=out["target"], v7=out["v7"])
        outputs.append(out)
    summary = summarize_runs(outputs)
    paired = paired_against(full, outputs)
    record = {"city": city, "control": name, "summary": summary, "full_minus_control": paired}
    (dest / "result.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    print(city, name, summary["all"], flush=True)
    del expert
    torch.cuda.empty_cache()
    return record


def train_expert(city, side, seed):
    import v7_explore as exp
    from v4_train import load_data

    dest = guard(side / "experts" / str(seed))
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "expert.pt").is_file() and (dest / "train.json").is_file():
        print(city, "expert", seed, "present", flush=True)
        return dest
    exp.OUT = dest
    exp.SEED = seed
    folder, a = load_data(city, False)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    exp.train(a)
    saved = torch.load(dest / "expert.pt", map_location="cpu", weights_only=True)
    if int(saved["seed"]) != seed or int(saved["epochs"]) != 12:
        raise RuntimeError(f"{city} expert {seed} checkpoint is incomplete")
    meta = {
        "city": city,
        "seed": seed,
        "seconds": time.monotonic() - start,
        "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "n": int(saved["n"]),
    }
    (dest / "train.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(city, "expert", seed, "trained", meta["seconds"], flush=True)
    return dest


def eval_independent(city, root, side):
    import v7_explore as exp
    import v7_intent as intent
    from v4_train import load_data

    bind_city(city, root)
    intent.Intent = intent._base_intent
    intent_dir, frozen_expert, _ = frozen_paths(city, root)
    intent.OUT = intent_dir
    folder, a = load_data(city, True)
    rows = np.flatnonzero(a["s"][a["q"]] > 0)
    take = np.flatnonzero(a["s"][a["q"][rows]] == 2)
    outputs = []
    per_seed = {}
    for seed in SEEDS:
        exp.OUT = frozen_expert if seed == 3407 else side / "experts" / str(seed)
        expert = exp.scores(folder, a, rows[take], seed)
        out, _, _, _ = score_seed(city, folder, a, seed, expert, POLICY, True)
        np.savez(guard(side / "experts" / f"test_{seed}.npz"), query=out["query"], uid=out["uid"],
                 group=out["group"], target=out["target"], v7=out["v7"])
        metrics = values(rank_np(out["v7"], out["target"]))
        new = out["group"] == 2
        per_seed[str(seed)] = {
            "all": dict(zip(FIELDS, metrics.mean(0).tolist())),
            "new": dict(zip(FIELDS, metrics[new].mean(0).tolist())),
            "expert": str(exp.OUT),
        }
        outputs.append(out)
        del expert
        torch.cuda.empty_cache()
    summary = summarize_runs(outputs)
    ndcg = [per_seed[str(s)]["all"]["NDCG@10"] for s in SEEDS]
    record = {
        "city": city,
        "protocol": "each ranking seed uses a catalog expert trained with the same seed",
        "seed_3407_expert": "frozen seed-3407 expert",
        "per_seed": per_seed,
        "summary": summary,
        "ndcg10_sample_sd": float(np.std(ndcg, ddof=1)),
    }
    guard(side / "experts" / "result.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    print(city, "independent", summary["all"], "sd", record["ndcg10_sample_sd"], flush=True)
    return record


def fusion_retune(city, root, side):
    import v7
    import v7_explore as exp
    import v7_intent as intent
    from v4_train import load_data

    bind_city(city, root)
    if not hasattr(intent, "_base_intent"):
        intent._base_intent = intent.Intent
    intent.Intent = intent._base_intent
    intent_dir, expert_dir, _ = frozen_paths(city, root)
    intent.OUT = intent_dir
    exp.OUT = expert_dir
    folder, a = load_data(city, False)
    rows = np.flatnonzero(a["s"][a["q"]] > 0)
    take = np.flatnonzero(a["s"][a["q"][rows]] == 1)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    expert = exp.scores(folder, a, rows[take], 3407)
    outputs = []
    for seed in SEEDS:
        out, _, _, _ = score_seed(city, folder, a, seed, expert, POLICY, False)
        outputs.append(out)
    selected = v7.development(outputs)
    policy = [float(x) for x in selected["selected"]["policy"]]
    record = {
        "city": city,
        "seconds": time.monotonic() - start,
        "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
        "feasible": selected["feasible"],
        "policy": policy,
        "selected": selected["selected"]["overall"],
        "transferred_policy": list(POLICY),
        "same_as_transferred": policy == [float(x) for x in POLICY],
    }
    del expert, outputs
    torch.cuda.empty_cache()
    dest = guard(side / "fusion")
    dest.mkdir(parents=True, exist_ok=True)
    if not record["same_as_transferred"]:
        folder, a = load_data(city, True)
        rows = np.flatnonzero(a["s"][a["q"]] > 0)
        take = np.flatnonzero(a["s"][a["q"][rows]] == 2)
        expert = exp.scores(folder, a, rows[take], 3407)
        test_out = []
        for seed in SEEDS:
            out, _, _, _ = score_seed(city, folder, a, seed, expert, policy, True)
            np.savez(guard(dest / f"test_{seed}.npz"), query=out["query"], uid=out["uid"],
                     group=out["group"], target=out["target"], v7=out["v7"])
            test_out.append(out)
        record["test"] = summarize_runs(test_out)
        del expert
        torch.cuda.empty_cache()
    (dest / "result.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    print(city, "fusion", policy, "same", record["same_as_transferred"], flush=True)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("city", choices=("NYC", "TKY", "CA"))
    parser.add_argument("--stage", choices=("reproduce", "fusion", "all"), default="all")
    args = parser.parse_args()
    root = setup(args.city)
    side = guard(OUT / args.city)
    side.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.stage == "fusion":
        fusion = fusion_retune(args.city, root, side)
        summary_path = side / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf8")) if summary_path.is_file() else {"city": args.city}
        summary["fusion"] = fusion
        guard(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf8")
        print(args.city, "fusion done", flush=True)
        return
    full = reproduce(args.city, root, side)
    if args.stage == "reproduce":
        return
    intent_dir, _, _ = frozen_paths(args.city, root)
    import v7_intent as intent
    controls = build_controls(intent)
    ablation = {}
    for name, cls in controls.items():
        train_ablation(args.city, side, name, cls, intent_dir)
        ablation[name] = eval_ablation(args.city, root, side, name, cls, full)
    for seed in (12050, 2026):
        train_expert(args.city, side, seed)
    independent = eval_independent(args.city, root, side)
    fusion = fusion_retune(args.city, root, side)
    summary = {"city": args.city, "ablation": {k: v["summary"] for k, v in ablation.items()},
               "independent": independent["summary"], "fusion": fusion}
    guard(side / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(args.city, "done", flush=True)


if __name__ == "__main__":
    main()

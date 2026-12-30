"""Combine per-query metrics over seeds before clustering by validation user."""
import argparse
import json
import numpy as np

from departure_results import values, metrics, paired
from v4_data import ROOT, V3


def summarize(city, test=False, seeds=(3407, 12050, 2026)):
    folder = ROOT / city
    name = "test" if test else "val"
    rows = []
    for seed in seeds:
        with np.load(folder/f"{name}_{seed}.npz") as a:
            rows.append(dict(a))
    first = rows[0]
    for a in rows[1:]:
        for key in ("query", "uid", "novel", "tune"):
            if not np.array_equal(first[key], a[key]):
                raise ValueError(f"{key} mismatch")
    uid, tune, novel = (first[k] for k in ("uid", "tune", "novel"))
    if np.intersect1d(uid[tune], uid[~tune]).size:
        raise ValueError("Tuning and check users overlap")
    base, selected = (np.stack([values(r[k]) for r in rows]) for k in ("baseline", "selected"))
    parts = {"test": ~tune} if test else {"tuning": tune, "check": ~tune, "all_validation": np.ones_like(tune)}
    result = dict(city=city, seeds=list(seeds), choices=[
        json.loads((folder/f"{name}_{s}.json").read_text())["selected"] for s in seeds])
    for k, mask in parts.items():
        result[k] = {}
        for section, cond in (("all", mask), ("novel", mask & novel), ("revisit", mask & ~novel)):
            if not cond.any():
                continue
            a, b = base[:,cond].mean(0), selected[:,cond].mean(0)
            info = dict(n=int(cond.sum()), users=int(len(np.unique(uid[cond]))),
                        v3=metrics(a), v4=metrics(b), paired=paired(b,a,uid[cond]),
                        per_seed_delta=[metrics(v[cond]-u[cond]) for u,v in zip(base,selected)])
            result[k][section] = info
            print(k, section, info["n"], "NDCG10", info["paired"]["NDCG@10"])
    if set(seeds) == {3407,12050,2026} and len(seeds)==3:
        previous = V3 / city / ("test3.json" if test else "validation3.json")
        ref = json.loads(previous.read_text())["metrics"]["direct"]
        full = result["test" if test else "all_validation"]
        result["baseline_minus_archived_pp"] = {
            sub: {k:v-ref[sub][k] for k,v in full[sub]["v3"].items()} for sub in full}
    (folder / f"summary_{name}.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("city", choices=["NYC","TKY","CA"])
    cli.add_argument("--test", action="store_true")
    summarize(**vars(cli.parse_args()))


"""Rebuild prefix features in a separate directory. No archived experiment is overwritten."""
import argparse
import json
from pathlib import Path
import numpy as np

import departure_data as dep
import v2_history
import v3_discovery

ROOT = Path("runs/departure_v4")
V3 = Path("runs/departure_v2")


def cache(city, test):
    return ROOT / city / ("through_test" if test else "through_val")


def prepare(city, test=False):
    folder = cache(city, test)
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "ready.json").exists():
        raise FileExistsError(f"Already prepared {folder}. Use the training CLI directly.")
    categories = []
    a, hashes = dep.read(city, include_test=test, category_names=categories)
    protocol = json.loads((dep.OUT / city / "protocol.json").read_text())
    if any(protocol["sha256"].get(k) != v for k, v in hashes.items()):
        raise ValueError("Data differs from the frozen V3 protocol. Rebuild the baseline first.")
    u, p, q = (a[k] for k in ("u", "p", "q"))
    off = dep.sizes_by_query(u, p, q, len(a["cat"]))
    ids = np.empty(off[-1], "i")
    x = np.empty((len(ids), dep.P), "f")
    g = np.zeros((len(q), 16), "f")
    dep.make(*(a[k] for k in "u p s same t h d cat xy q".split()), off, ids, x, g)
    for start in range(0, len(x), 250000):
        if not np.isfinite(x[start:start + 250000]).all():
            raise ValueError("Invalid history")
    np.save(folder / "mem.npy", x.astype("e"))
    del x
    y = p[q]
    loc = np.flatnonzero(ids == np.repeat(y, np.diff(off)))
    row = np.searchsorted(off, loc, side="right") - 1
    repeat = np.full(len(q), -1)
    repeat[row] = loc - off[row]
    np.savez(folder / "data.npz", **a, off=off, ids=ids, G=g, repeat=repeat)
    novel = np.zeros(len(p), "f")
    novel[np.unique(u * len(a["cat"]) + p, return_index=True)[1]] = 1
    extra = np.zeros((len(q), 16), "f")
    z = np.empty((len(ids), 12), "f")
    v2_history.build(*(a[k] for k in "u p t h d cat same xy q".split()), off, ids, novel, extra, z)
    np.save(folder / "context.npy", extra)
    np.save(folder / "contrast.npy", z.astype("e"))
    del z
    # Frozen discovery scores are never used as training features.
    v3_discovery.run(city, source=folder, dest=folder, eval_only=True)
    info = dict(city=city, include_test=test, sha256=hashes, sizes=np.bincount(a["s"][q]).tolist(),
                categories=categories)
    (folder / "ready.json").write_text(json.dumps(info, indent=2))
    print("Prepared", folder, info["sizes"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("city", choices=["NYC", "TKY", "CA"])
    cli.add_argument("--include-test", action="store_true")
    args = cli.parse_args()
    prepare(args.city, args.include_test)


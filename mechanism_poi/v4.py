"""Single entry point for the V4 offline pipeline. Defaults to validation only."""
import argparse
from pathlib import Path

from v4_data import ROOT, prepare, cache
from v4_rank import predict
from v4_semantic import fit as fit_portable
from v4_summary import summarize
from v4_train import fit_memory


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("city", choices=["NYC", "TKY", "CA"])
    cli.add_argument("--stage", choices=["validate", "replay", "test"], default="validate")
    cli.add_argument("--seeds", type=int, nargs="+", choices=[3407,12050,2026], default=[3407,12050,2026])
    cli.add_argument("--retrain", action="store_true", help="Replace V4 weights for the selected seeds")
    args = cli.parse_args()
    if args.retrain and args.stage != "validate":
        cli.error("--retrain is only allowed with validate")
    if len(set(args.seeds)) != len(args.seeds):
        cli.error("Duplicate seed")
    if not Path("mechanism_poi/v4.py").is_file():
        cli.error("Run from the project root")
    test = args.stage == "test"
    city = args.city
    folder = ROOT / city
    if args.stage != "validate":
        for s in args.seeds:
            if not (folder / f"policy_{s}.json").exists():
                cli.error("Need locked validation policies first")
    if not (cache(city,test)/"ready.json").exists():
        prepare(city, test)
    for s in args.seeds:
        if args.stage == "validate":
            if args.retrain or not (folder / f"memory_{s}.pt").exists():
                fit_memory(city, s, 10)
            if args.retrain or not (folder / f"portable_{s}.pt").exists():
                fit_portable(city, s, epochs=4, batch=512, length=16, dim=96)
        predict(city, s, test=test, export=args.stage != "validate")
    if len(args.seeds) == 3:
        summarize(city, test, args.seeds)


if __name__ == "__main__":
    main()


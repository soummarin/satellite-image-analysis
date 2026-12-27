"""Train one configuration: python scripts/train.py configs/classification.yaml --set seed=1"""

from __future__ import annotations

import argparse

from terrascope.training.engine import test, train
from terrascope.utils.config import load_config

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--test", action="store_true", help="also open the test split")
    args = parser.parse_args()
    run = train(load_config(args.config, args.set))
    if args.test:
        test(run)
    print(run.folder)

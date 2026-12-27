"""Validate raw downloads, convert them to one layout and write splits."""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from terrascope.data import eurosat
from terrascope.data.prepare_pairs import prepare_levir, prepare_oscd
from terrascope.data.splits import leakage_report, random_split, spatial_split
from terrascope.utils.paths import processed_dir, splits_dir


def prepare_eurosat() -> dict:
    report = eurosat.prepare()
    index = pd.read_csv(processed_dir() / "eurosat_ms" / "index.csv")
    splits_dir().mkdir(parents=True, exist_ok=True)
    report["splits"] = {}
    for name, split in (("spatial_v1", spatial_split(index)), ("random_v1", random_split(index))):
        pd.DataFrame({"filename": index["filename"], "split": split}).to_csv(
            splits_dir() / f"eurosat_{name}.csv", index=False
        )
        report["splits"][name] = leakage_report(index, split)
        report["splits"][name]["classes"] = pd.crosstab(
            index["label"].map(lambda i: eurosat.CLASSES[i]), split
        ).to_dict("index")
    (splits_dir() / "eurosat_report.json").write_text(json.dumps(report, indent=2))
    return report


STEPS = {"eurosat_ms": prepare_eurosat, "oscd": prepare_oscd, "levir_cd": prepare_levir}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=STEPS)
    for key in parser.parse_args().datasets:
        try:
            print(json.dumps(STEPS[key](), indent=2))
        except FileNotFoundError as err:
            sys.exit(str(err))

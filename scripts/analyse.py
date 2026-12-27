"""Recompute study summaries from stored runs and downloaded references.

  python scripts/analyse.py                        every study whose inputs are present
  python scripts/analyse.py classification         one study
  python scripts/analyse.py --out /tmp/check       write elsewhere and leave stored summaries alone

No model is trained. A study without its inputs is skipped, and its stored summary stays as it is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from terrascope.studies import classification, pseudo_labels, robustness
from terrascope.utils.paths import results_dir


def pseudo(folder: Path) -> dict:
    frame, arrays = pseudo_labels.measure()
    frame.round(5).to_csv(folder / "pseudo_labels_tiles.csv", index=False)
    return pseudo_labels.summarise(frame, arrays)


STUDIES = {
    "classification": lambda _: classification.summarise(),
    "leakage_shared_patches": lambda _: classification.shared_patches(),
    "pseudo_labels": pseudo,
    "uncertainty": lambda _: robustness.uncertainty(),
    "clouds": lambda _: robustness.clouds(),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("studies", nargs="*", metavar="STUDY", help=", ".join(STUDIES))
    parser.add_argument("--out", type=Path, default=results_dir().parent / "summaries")
    args = parser.parse_args(argv)
    if unknown := sorted(set(args.studies) - set(STUDIES)):
        parser.error(f"unknown study {unknown[0]!r}; choose from {', '.join(STUDIES)}")
    args.out.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    for name in args.studies or STUDIES:
        try:
            result = STUDIES[name](args.out)
        except FileNotFoundError as err:
            print(f"{name}: skipped, input missing ({err})")
            skipped += 1
            continue
        (args.out / f"{name}.json").write_text(json.dumps(result, indent=2))
        print(f"{name}: written to {args.out / f'{name}.json'}")
        written += 1
    # A study asked for by name has to succeed. A plain run succeeds if anything could be done.
    return 1 if (args.studies and skipped) or not written else 0


if __name__ == "__main__":
    sys.exit(main())

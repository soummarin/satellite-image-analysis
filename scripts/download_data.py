"""Download datasets. Shows size and licence, and asks before anything large."""

from __future__ import annotations

import argparse
import shutil
import sys

from terrascope.data.catalog import CATALOG
from terrascope.data.download import DownloadError, download
from terrascope.utils.paths import data_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", choices=[[], *CATALOG], help="dataset keys")
    parser.add_argument("--yes", action="store_true", help="skip the size prompt")
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()
    if not args.datasets:
        for item in CATALOG.values():
            size = sum(f.size_mb or 0 for f in item.files)
            print(f"{item.key:22} {size or '?':>7} MB  {item.licence}\n{'':32}{item.source}")
        return 0
    failed = 0
    for key in args.datasets:
        item = CATALOG[key]
        size = sum(f.size_mb or 0 for f in item.files)
        print(f"{item.title}: about {size:,.0f} MB, licence: {item.licence}")
        data_dir().mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(data_dir()).free / 1e6
        if free < size * 2.5:
            print(f"  skipped: needs about {size * 2.5:,.0f} MB free, found {free:,.0f} MB")
            failed += 1
            continue
        if not args.yes and size > 100 and input("  Download? [y/N] ").lower() != "y":
            continue
        try:
            print(f"  ready in {download(key, extract=not args.no_extract)}")
        except DownloadError as err:
            print(f"  FAILED: {err}\n  {item.manual}")
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

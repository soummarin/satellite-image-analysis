"""List and export harmonised Level-1C scenes for the Algerian case studies.

  python scripts/export_sentinel2.py tlemcen --list 2017-06-01 2017-09-30
  python scripts/export_sentinel2.py oran --pair 2017-06-01:2017-09-30 2026-06-01:2026-09-30

A pair uses the same season and relative orbit area, to limit seasonal and viewing differences.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from terrascope.geospatial.earth_engine import SITES, box_grid, connect, list_scenes, read_scene
from terrascope.geospatial.raster import write_geotiff
from terrascope.preprocessing.bands import CANONICAL
from terrascope.utils.paths import processed_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("site", choices=SITES)
    parser.add_argument("--list", nargs=2, metavar=("START", "END"))
    parser.add_argument("--pair", nargs=2, metavar=("START:END", "START:END"))
    parser.add_argument("--max-cloud", type=float, default=5)
    args = parser.parse_args()
    if not (args.list or args.pair):
        parser.error("choose --list or --pair")
    try:
        ee = connect()
    except RuntimeError as err:
        print(err)
        return 1
    box = SITES[args.site]
    if args.list:
        scenes = list_scenes(ee, box, *map(date.fromisoformat, args.list), args.max_cloud)
        for s in scenes:
            print(f"{s['date']}  cloud {s['cloud']:5.1f}%  {s['scene']}")
        print(f"{len(scenes)} scenes cover {args.site}")
        return 0 if scenes else 1
    grid, out = box_grid(box), processed_dir() / "case_studies" / args.site
    record = {}
    for name, window in zip(("before", "after"), args.pair, strict=True):
        scenes = list_scenes(ee, box, *map(date.fromisoformat, window.split(":")), args.max_cloud)
        if not scenes:
            print(f"No scene under {args.max_cloud}% cloud covers {args.site} in {window}")
            return 1
        record[name] = scenes[0]
        write_geotiff(
            out / f"{name}.tif",
            read_scene(ee, scenes[0]["id"], grid),
            grid,
            descriptions=list(CANONICAL),
            tags={"scene": scenes[0]["scene"], "level": "L1C", "harmonised": True},
        )
    (out / "scenes.json").write_text(json.dumps(record, indent=2))
    print(f"Written to {out}: {record['before']['date']} and {record['after']['date']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

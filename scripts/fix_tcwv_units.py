#!/usr/bin/env python3
"""Correct the tcwv metadata in existing sfc files (values are NOT changed).

NORA3 labels lwe_thickness_of_atmosphere_mass_content_of_water_vapor with
units "m", but the values are kg m-2 (= mm): 1.5-17 in winter, up to ~40 in
summer. Files written before this fix carry units "m"; this script sets units,
standard_name and long_name of tcwv to the values in nora3_6h/config.py and
appends a line to the global history attribute. Files already corrected are
skipped, so the script can be rerun safely.

  python3 scripts/fix_tcwv_units.py --year 2020 --dry-run
  python3 scripts/fix_tcwv_units.py --year 2020
  qsub scripts/submit_fix_tcwv.sh            # all years, one per task
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import netCDF4  # noqa: E402

from nora3_6h import config as C  # noqa: E402

NEW = {k: C.SFC_META["tcwv"][k] for k in ("units", "standard_name", "long_name")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int)
    ap.add_argument("--task-id", type=int, help="SGE array task: year = 1960 + task id")
    ap.add_argument("--out", default=C.OUT_ROOT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.task_id is not None:
        args.year = 1960 + args.task_id
    if args.year is None:
        ap.error("give --year or --task-id")

    files = sorted((Path(args.out) / "sfc" / f"{args.year:04d}").glob("*/nora3_sfc_*.nc"))
    stamp = f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}"
    n_fix = n_ok = n_other = 0
    for p in files:
        with netCDF4.Dataset(p, "r" if args.dry_run else "a") as ds:
            v = ds.variables["tcwv"]
            units = getattr(v, "units", "")
            if units == NEW["units"]:
                n_ok += 1
                continue
            if units != "m":
                n_other += 1
                print(f"unexpected units '{units}' in {p}, left unchanged")
                continue
            n_fix += 1
            if args.dry_run:
                continue
            v.setncatts(NEW)
            hist = getattr(ds, "history", "")
            ds.history = (hist + "\n" if hist else "") + (
                f"{stamp} tcwv metadata corrected: units 'm' -> '{NEW['units']}', standard_name -> "
                f"'{NEW['standard_name']}' (values unchanged; NORA3 metadata error)")
    verb = "would correct" if args.dry_run else "corrected"
    print(f"{args.year}: {len(files)} sfc files, {verb} {n_fix}, already OK {n_ok}, unexpected {n_other}")
    return 1 if n_other else 0


if __name__ == "__main__":
    sys.exit(main())

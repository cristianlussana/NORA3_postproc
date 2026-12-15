#!/usr/bin/env python3
"""Extract a few days of daily fields in all three definitions (report Figure R4).

  python3 scripts/daily_case.py --start 2023-08-06 --end 2023-08-09 --out /lustre/storeB/project/metkl/klinogrid/tmp/daily_case.nc

Output: one small NetCDF file with <var>_<def>(day, y, x) for each variable and
definition (0606, 1818, 0000), plus latitude, longitude and the window of each day.
Values are rounded to 0.1 (least_significant_digit=1) to keep the file small.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import netCDF4  # noqa: E402
import numpy as np  # noqa: E402

from nora3_6h import config as C  # noqa: E402
from nora3_6h import daily as D  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", required=True, help="first day label, YYYY-MM-DD")
    p.add_argument("--end", required=True, help="last day label, YYYY-MM-DD")
    p.add_argument("--vars", default="tp,mx2t,mn2t")
    p.add_argument("--daily", default=C.DAILY_ROOT)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    d0, d1 = dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end)
    days = [d0 + dt.timedelta(days=k) for k in range((d1 - d0).days + 1)]
    names = a.vars.split(",")
    with netCDF4.Dataset(a.out, "w") as out:
        out.createDimension("day", len(days))
        out.createDimension("bnds", 2)
        t = out.createVariable("day", "f8", ("day",))
        t.units = C.TIME_UNITS
        t.long_name = "day label D at 00 UTC"
        t[:] = [(dt.datetime(d.year, d.month, d.day) - C.TIME_REF).total_seconds() / 3600 for d in days]
        first = True
        for defn in D.DEFINITIONS:
            wb = out.createVariable(f"window_{defn}", "f8", ("day", "bnds"))
            wb.units = C.TIME_UNITS
            wb[:] = [[(w - C.TIME_REF).total_seconds() / 3600 for w in D.window(defn, d)] for d in days]
            vs = {}
            for i, d in enumerate(days):
                f = D.daily_path(a.daily, defn, "sfc", d.year, d.month)
                with netCDF4.Dataset(f) as ds:
                    if first:
                        out.createDimension("y", ds.dimensions["y"].size)
                        out.createDimension("x", ds.dimensions["x"].size)
                        for n in ("latitude", "longitude"):
                            v = out.createVariable(n, "f4", ("y", "x"), zlib=True, complevel=4)
                            v.units = ds.variables[n].units
                            v[:] = ds.variables[n][:]
                        first = False
                    tt = netCDF4.num2date(ds.variables["time"][:], ds.variables["time"].units)
                    k = [j for j, x in enumerate(tt) if (x.year, x.month, x.day) == (d.year, d.month, d.day)]
                    if not k:
                        sys.exit(f"{f}: day {d} not found")
                    for n in names:
                        if n not in vs:
                            vs[n] = out.createVariable(f"{n}_{defn}", "f4", ("day", "y", "x"), zlib=True,
                                                       complevel=4, shuffle=True, least_significant_digit=1)
                            vs[n].units = ds.variables[n].units
                            vs[n].long_name = f"{ds.variables[n].long_name}, definition {defn}"
                        vs[n][i] = ds.variables[n][k[0]]
            print(f"{defn}: {len(days)} days, {', '.join(names)}")
    print(f"written {a.out}")


if __name__ == "__main__":
    main()

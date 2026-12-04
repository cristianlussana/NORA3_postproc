#!/usr/bin/env python3
"""Create the invariant file (lat, lon, z, lsm, grid bearing) for the 6-hourly archive.

Run once, interactively:
  python scripts/make_invariant.py --date 2020-01-01T00

* z     : surface geopotential (m2 s-2) from the fp file (run --date, lead +6)
* lsm   : land-sea mask derived from the SURFEX SST field (1 = land, 0 = sea):
          SST is undefined over land. Lakes are counted as land if SURFEX
          leaves SST undefined there.
* grid_bearing : angle (deg, clockwise from true north) of the grid +y axis,
          used to rotate x_wind/y_wind to eastward/northward wind.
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
from nora3_6h import domain  # noqa: E402
from nora3_6h.process import read2d  # noqa: E402
from nora3_6h.winds import rotation_from_dataset  # noqa: E402
from nora3_6h.writer import Grid, write_invariant  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default="2020-01-01T00", help="forecast run to take the fields from")
    ap.add_argument("--lead", type=int, default=6)
    ap.add_argument("--src", default=C.SRC_ROOT)
    ap.add_argument("--out", default=C.OUT_ROOT)
    args = ap.parse_args(argv)

    run = dt.datetime.strptime(args.date, "%Y-%m-%dT%H")
    fp = C.fp_path(args.src, run, args.lead)
    sfx = C.sfx_path(args.src, run, args.lead)

    with netCDF4.Dataset(fp) as ds:
        grid = Grid(ds)
        rot = rotation_from_dataset(ds)
        ys, xs = domain.slices()
        lat = np.asarray(ds.variables["latitude"][ys, xs], dtype=np.float64)
        lon = np.asarray(ds.variables["longitude"][ys, xs], dtype=np.float64)
        z = read2d(ds, "surface_geopotential")

    fields = {"z": z, "grid_bearing": rot.beta_deg}
    metas = {
        "z": {"units": "m2 s-2", "standard_name": "surface_geopotential", "long_name": "Surface geopotential"},
        "grid_bearing": {"units": "degree", "long_name": "Bearing of the grid +y axis, clockwise from true north. "
                         "u = x*cos(b) + y*sin(b); v = -x*sin(b) + y*cos(b)"},
    }
    sources = [fp.name]
    if sfx.exists():
        with netCDF4.Dataset(sfx) as ds:
            sst = read2d(ds, "SST")
        lsm = np.where(np.isnan(sst), 1.0, 0.0).astype(np.float32)
        frac = float(lsm.mean())
        print(f"lsm: land fraction of the domain = {frac:.3f}")
        if frac in (0.0, 1.0):
            print("WARNING: SST is either everywhere or nowhere defined; lsm is not meaningful", file=sys.stderr)
        fields["lsm"] = lsm
        metas["lsm"] = {"units": "1", "standard_name": "land_binary_mask",
                        "long_name": "Land-sea mask (1 = land, 0 = sea), from undefined SURFEX SST"}
        sources.append(sfx.name)
    else:
        print(f"WARNING: {sfx} not found, no lsm written", file=sys.stderr)

    out = Path(args.out) / C.INVARIANT_NAME
    write_invariant(out, grid, lat, lon, fields, metas, " ".join(sources))
    print(f"domain: {domain.describe()}")
    print(f"wrote {out}  (grid {lat.shape[0]} x {lat.shape[1]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

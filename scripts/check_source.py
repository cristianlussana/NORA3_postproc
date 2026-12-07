#!/usr/bin/env python3
"""Sanity checks on the NORA3 source files for one forecast run. Run this first.

  python scripts/check_source.py --run 2020-07-01T00

Prints, for leads +3..+9:
  * domain means of the fields treated as ACCUMULATED from forecast start
    (they should grow with lead time; for e/es check the sign convention)
  * domain means of hourly fields (t2m, tmax, tmin, gust)
  * the wind-rotation check (rotated u10/v10 vs NORA3 wind_speed/direction)
  * the levels found for total cloud cover and the pressure levels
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
from nora3_6h.process import _level_index, read2d  # noqa: E402
from nora3_6h.winds import rotation_from_dataset, uv_from_speed_direction  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="2020-07-01T00", help="forecast run YYYY-MM-DDTHH")
    ap.add_argument("--src", default=C.SRC_ROOT)
    args = ap.parse_args(argv)
    run = dt.datetime.strptime(args.run, "%Y-%m-%dT%H")

    acc_names = {k: src for k, (src, _) in C.ACCUMULATED.items()}
    hourly = {"t2m": C.SRC_T2M, "tmax": C.SRC_TMAX, "tmin": C.SRC_TMIN,
              "gust_x": C.SRC_GUST_X, "gust_y": C.SRC_GUST_Y}

    print(f"run {run:%Y-%m-%d %H} UTC, src {args.src}\n")
    print("lead  " + "  ".join(f"{k:>10s}" for k in list(acc_names) + list(hourly)))
    rot = None
    for lead in range(3, 10):
        p = C.fp_path(args.src, run, lead)
        if not p.exists():
            print(f"+{lead}   MISSING {p}")
            continue
        with netCDF4.Dataset(p) as ds:
            if rot is None:
                rot = rotation_from_dataset(ds)
                print(f"(grid bearing {rot.beta_deg.min():.1f} .. {rot.beta_deg.max():.1f} deg)")
            vals = [float(np.nanmean(read2d(ds, s))) for s in acc_names.values()]
            vals += [float(np.nanmean(read2d(ds, s))) for s in hourly.values()]
            print(f"+{lead}   " + "  ".join(f"{v:10.4g}" for v in vals))
            if lead == 6:
                u, v = rot.to_earth(read2d(ds, C.SRC_U10_X), read2d(ds, C.SRC_U10_Y))
                ur, vr = uv_from_speed_direction(read2d(ds, C.SRC_WS10), read2d(ds, C.SRC_WD10))
                x, y = read2d(ds, C.SRC_U10_X), read2d(ds, C.SRC_U10_Y)
                wind_msg = (f"wind check at +6: RMS(rotated - from speed/dir) = "
                            f"{np.sqrt(np.nanmean((u-ur)**2+(v-vr)**2)):.4f} m/s; "
                            f"RMS(unrotated - from speed/dir) = {np.sqrt(np.nanmean((x-ur)**2+(y-vr)**2)):.4f} m/s")
                kp = _level_index(ds, "air_temperature_pl", C.PRESSURE_LEVELS)
                lev_msg = f"pressure level indices {kp} for {C.PRESSURE_LEVELS} hPa"
                if C.SRC_CLOUD in ds.variables:
                    k = _level_index(ds, C.SRC_CLOUD, C.TCC_HEIGHT)
                    tcc_all = [float(np.nanmean(ds.variables[C.SRC_CLOUD][0, i])) for i in
                               range(ds.variables[C.SRC_CLOUD].shape[1])]
                    cl_msg = (f"total cloud cover = {C.SRC_CLOUD}[height index {k}]; domain mean per height: "
                              + ", ".join(f"{c:.2f}" for c in tcc_all))
                else:
                    cl_msg = (f"WARNING: {C.SRC_CLOUD} missing -> tcc will be derived from low/medium/high "
                              f"({C.TCC_FALLBACK_METHOD} overlap)")
                parts = {n: float(np.nanmean(read2d(ds, n))) for n in C.SRC_CLOUD_LMH if n in ds.variables}
    print()
    if rot is not None:
        print(wind_msg)
        print(lev_msg)
        print(cl_msg)
        print("low/medium/high cloud domain means:", {k: round(v, 3) for k, v in parts.items()})
    print("\nExpected: accumulated columns grow (or for e/es, change monotonically in sign) with lead;"
          "\n          wind check RMS(rotated) small (<0.1), RMS(unrotated) large.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

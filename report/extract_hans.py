#!/usr/bin/env python3
"""Data of Figure 2 (storm Hans): msl, u10, v10, tp at four 6-hourly steps, plus latitude,
longitude, lsm and grid_bearing from the invariant file. Run on PPI (about 30 MB):

  python3 report/extract_hans.py --out /lustre/storeB/project/metkl/klinogrid/tmp/hans_fig2.nc
"""
import argparse

import xarray as xr

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--archive", default="/lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly")
p.add_argument("--times", nargs="+", default=["2023080712", "2023080800", "2023080812", "2023080900"])
p.add_argument("--out", default="/lustre/storeB/project/metkl/klinogrid/tmp/hans_fig2.nc")
a = p.parse_args()
OUT = a.archive
ds = xr.concat([xr.open_dataset(f"{OUT}/sfc/{t[:4]}/{t[4:6]}/nora3_sfc_{t}.nc")[["msl", "u10", "v10", "tp"]]
                for t in a.times], dim="time")
inv = xr.open_dataset(f"{OUT}/nora3_invariant.nc")[["latitude", "longitude", "lsm", "grid_bearing"]]
inv = inv.assign(latitude=inv.latitude.astype("float32"), longitude=inv.longitude.astype("float32"))
out = xr.merge([ds, inv])
out.to_netcdf(a.out, encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars})
print(out)
print(f"written {a.out}")

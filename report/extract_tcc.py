#!/usr/bin/env python3
"""Data of Figure 3 (total cloud cover fallback): histograms and statistics of derived vs.
real tcc for 24 NORA3 runs, and the full fields of two cases. Reads the NORA3 fp files
(+6 h) with the code of the archive, so domain and formula are exactly those used there.
Run on PPI from the repository folder (about a minute, 5-10 MB):

  python3 report/extract_tcc.py --out /lustre/storeB/project/metkl/klinogrid/tmp/fig3_tcc.nc

The printed statistics are those of scripts/compare_tcc.py (RMSE 0.055 for 'random').
"""
import argparse
import datetime as dt
import sys
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nora3_6h import config as C  # noqa: E402
from nora3_6h.process import read2d, tcc_from_layers  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--src", default=C.SRC_ROOT)
p.add_argument("--maps", nargs=2, default=["2009-01-15T12", "2020-01-15T00"])
p.add_argument("--out", default="/lustre/storeB/project/metkl/klinogrid/tmp/fig3_tcc.nc")
a = p.parse_args()

runs = [f"{y}-{m:02d}-15T{h:02d}" for y in (1995, 2009, 2020) for m in (1, 4, 7, 10) for h in (0, 12)]
maps = a.maps
edges = np.linspace(0, 1, 51)
hist = {m: np.zeros((50, 50)) for m in ("random", "max")}
stats, fields = [], {}
for r in runs:
    t = dt.datetime.strptime(r, "%Y-%m-%dT%H")
    with netCDF4.Dataset(C.fp_path(a.src, t, 6)) as ds:
        tcc = read2d(ds, C.SRC_CLOUD, C.TCC_HEIGHT)
        L, M, H = (read2d(ds, n) for n in C.SRC_CLOUD_LMH)
    ok = np.isfinite(tcc)
    row = [r]
    for m in ("random", "max"):
        est = tcc_from_layers(L, M, H, m)
        hist[m] += np.histogram2d(tcc[ok], est[ok], bins=[edges, edges])[0]
        e = (est - tcc)[ok]
        row += [float(e.mean()), float(np.sqrt((e ** 2).mean())), float(np.corrcoef(est[ok], tcc[ok])[0, 1])]
    stats.append(row)
    print(row)
    if r in maps:
        fields[r] = (tcc, tcc_from_layers(L, M, H, "random"))

with netCDF4.Dataset(a.out, "w") as out:
    out.createDimension("bin", 50); out.createDimension("edge", 51); out.createDimension("run", len(runs))
    out.createDimension("case", len(maps)); ny, nx = next(iter(fields.values()))[0].shape
    out.createDimension("y", ny); out.createDimension("x", nx)
    out.createVariable("edges", "f4", ("edge",))[:] = edges
    for m in hist:
        v = out.createVariable(f"hist_{m}", "f8", ("bin", "bin")); v[:] = hist[m]
        v.comment = "first index: real tcc, second: derived tcc"
    st = np.array([s[1:] for s in stats])
    for i, n in enumerate(["bias_random", "rmse_random", "corr_random", "bias_max", "rmse_max", "corr_max"]):
        out.createVariable(n, "f4", ("run",))[:] = st[:, i]
    out.runs = " ".join(runs); out.cases = " ".join(maps)
    for k, n in enumerate(["tcc_real", "tcc_derived"]):
        v = out.createVariable(n, "f4", ("case", "y", "x"), zlib=True, complevel=4, least_significant_digit=3)
        v[:] = np.stack([fields[c][k] for c in maps])
print(f"written {a.out}")

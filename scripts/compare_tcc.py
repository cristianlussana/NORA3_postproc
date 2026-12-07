#!/usr/bin/env python3
"""How well can total cloud cover be derived from low/medium/high cloud cover?

Uses runs where NORA3 has both cloud_area_fraction (the real total cloud cover)
and low/medium/high cloud cover, and compares the real value with

    random : 1 - (1-L)(1-M)(1-H)      (random overlap between layers)
    max    : max(L, M, H)              (maximum overlap)

over the archive domain (domain.json). Use the result to choose
TCC_FALLBACK_METHOD in nora3_6h/config.py, used where cloud_area_fraction is
missing (2010-08 .. 2012-01).

  python3 scripts/compare_tcc.py                                # default: 4 seasons x 3 years
  python3 scripts/compare_tcc.py --runs 2012-02-01T00 2009-07-01T12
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
from nora3_6h.process import read2d, tcc_from_layers  # noqa: E402

DEFAULT_RUNS = [f"{y}-{m:02d}-15T{h:02d}" for y in (1995, 2009, 2020)
                for m in (1, 4, 7, 10) for h in (0, 12)]
METHODS = ("random", "max")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="forecast runs YYYY-MM-DDTHH")
    ap.add_argument("--lead", type=int, default=6)
    ap.add_argument("--src", default=C.SRC_ROOT)
    args = ap.parse_args(argv)

    print(f"domain: {domain.describe()}\n")
    print(f"{'run':16s} {'mean TCC':>8s} | " + " | ".join(
        f"{m:>6s}: bias   rmse   corr" for m in METHODS))
    acc = {m: {"err2": 0.0, "err": 0.0, "n": 0} for m in METHODS}
    allx, ally = [], {m: [] for m in METHODS}
    for r in args.runs:
        run = dt.datetime.strptime(r, "%Y-%m-%dT%H")
        p = C.fp_path(args.src, run, args.lead)
        if not p.exists():
            print(f"{r:16s} missing {p}")
            continue
        with netCDF4.Dataset(p) as ds:
            if C.SRC_CLOUD not in ds.variables:
                print(f"{r:16s} no {C.SRC_CLOUD} in this file (cannot compare)")
                continue
            tcc = read2d(ds, C.SRC_CLOUD, C.TCC_HEIGHT)
            low, med, high = (read2d(ds, n) for n in C.SRC_CLOUD_LMH)
        ok = np.isfinite(tcc)
        row = f"{r:16s} {np.nanmean(tcc):8.3f} | "
        cols = []
        sub = slice(None, None, 7)  # thin out for the correlation over all runs
        allx.append(tcc[ok][sub])
        for m in METHODS:
            est = tcc_from_layers(low, med, high, m)
            e = (est - tcc)[ok]
            acc[m]["err"] += float(e.sum())
            acc[m]["err2"] += float((e ** 2).sum())
            acc[m]["n"] += int(e.size)
            corr = float(np.corrcoef(est[ok], tcc[ok])[0, 1])
            cols.append(f"{'':6s}  {e.mean():+.3f}  {np.sqrt((e ** 2).mean()):.3f}  {corr:.3f}")
            ally[m].append(est[ok][sub])
        print(row + " | ".join(cols))

    if not allx:
        print("\nno run with both fields found")
        return 1
    x = np.concatenate(allx)
    print("\nALL RUNS")
    best = None
    for m in METHODS:
        n = acc[m]["n"]
        bias, rmse = acc[m]["err"] / n, np.sqrt(acc[m]["err2"] / n)
        corr = float(np.corrcoef(np.concatenate(ally[m]), x)[0, 1])
        print(f"  {m:6s}: bias {bias:+.3f}  rmse {rmse:.3f}  corr {corr:.3f}")
        if best is None or rmse < best[1]:
            best = (m, rmse)
    print(f"\nlowest RMSE: '{best[0]}'   (currently TCC_FALLBACK_METHOD = '{C.TCC_FALLBACK_METHOD}')")
    return 0


if __name__ == "__main__":
    sys.exit(main())

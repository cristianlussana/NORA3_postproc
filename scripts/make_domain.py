#!/usr/bin/env python3
"""Compute the NORA3 crop that covers a target domain plus a buffer -> domain.json.

The target is any netCDF file (local path or OPeNDAP URL) with 2-D latitude and
longitude, e.g. a MET Nordic analysis file. The crop is the smallest rectangle
of NORA3 grid cells that contains the whole target domain with at least
`--buffer-km` on every side, clipped to the NORA3 grid where NORA3 does not
reach that far.

  python3 scripts/make_domain.py \\
      --target https://thredds.met.no/thredds/dodsC/metpplatest/met_analysis_1_0km_nordic_20261201T10Z.nc \\
      --buffer-km 200

Writes domain.json in the repository root (use --dry-run to only print). Commit
domain.json: every job reads it, so the whole archive uses the same crop.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import netCDF4  # noqa: E402
import numpy as np  # noqa: E402

from nora3_6h import config as C  # noqa: E402
from nora3_6h.domain import DEFAULT_FILE, lcc_forward  # noqa: E402


def map_factor(lat, proj) -> np.ndarray:
    """Scale factor k of the spherical LCC projection (grid distance / true distance)."""
    sp = np.atleast_1d(proj.standard_parallel).astype(float)
    p1, p2 = np.radians(sp[0]), np.radians(sp[-1])
    t = lambda p: np.tan(np.pi / 4 + p / 2)  # noqa: E731
    n = np.sin(p1) if np.isclose(p1, p2) else np.log(np.cos(p1) / np.cos(p2)) / np.log(t(p2) / t(p1))
    F = np.cos(p1) * t(p1) ** n / n
    phi = np.radians(np.asarray(lat, dtype=float))
    return n * F / t(phi) ** n / np.cos(phi)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="netCDF file or OPeNDAP URL of the target domain")
    ap.add_argument("--lat", default="latitude", help="name of the 2-D latitude variable in the target")
    ap.add_argument("--lon", default="longitude", help="name of the 2-D longitude variable in the target")
    ap.add_argument("--buffer-km", type=float, default=200.0)
    ap.add_argument("--nora3", default=None, help="NORA3 fp file used as grid reference "
                    "(default: run 2020-01-01T00, lead +6 under the NORA3 root)")
    ap.add_argument("--src", default=C.SRC_ROOT)
    ap.add_argument("--out", default=str(DEFAULT_FILE), help="domain file to write")
    ap.add_argument("--dry-run", action="store_true", help="print the result, do not write the file")
    args = ap.parse_args(argv)

    ref = args.nora3 or str(C.fp_path(args.src, dt.datetime(2020, 1, 1, 0), 6))

    # ---- NORA3 grid and a self-check of the projection formula
    with netCDF4.Dataset(ref) as ds:
        proj = ds.variables["projection_lambert"]
        proj_attrs = {k: proj.getncattr(k) for k in proj.ncattrs()}
        x = np.asarray(ds.variables["x"][:], dtype=float)
        y = np.asarray(ds.variables["y"][:], dtype=float)
        ny, nx = y.size, x.size
        jj = [0, 0, ny - 1, ny - 1, ny // 2]
        ii = [0, nx - 1, 0, nx - 1, nx // 2]
        la = np.array([ds.variables["latitude"][j, i] for j, i in zip(jj, ii)])
        lo = np.array([ds.variables["longitude"][j, i] for j, i in zip(jj, ii)])
        px, py = lcc_forward(la, lo, proj)
        err = max(np.max(np.abs(px - x[ii])), np.max(np.abs(py - y[jj])))
        if err > 100.0:
            raise RuntimeError(f"projection formula does not reproduce the NORA3 grid (error {err:.0f} m)")
        dx = float(np.median(np.diff(x)))
        dy = float(np.median(np.diff(y)))

        # ---- target domain: its boundary decides the bounding box
        with netCDF4.Dataset(args.target) as tg:
            lat_v, lon_v = tg.variables[args.lat], tg.variables[args.lon]
            if lat_v.ndim != 2:
                raise ValueError(f"{args.lat} in the target must be 2-D, has dims {lat_v.dimensions}")
            tny, tnx = lat_v.shape
            # one request per variable: strided or many small reads over OPeNDAP can be
            # split into very many requests and get rejected (HTTP 429 Too Many Requests)
            lat_all = np.asarray(lat_v[:], dtype=float)
            lon_all = np.asarray(lon_v[:], dtype=float)
        blat = np.concatenate([lat_all[0, :], lat_all[-1, :], lat_all[:, 0], lat_all[:, -1]])
        blon = np.concatenate([lon_all[0, :], lon_all[-1, :], lon_all[:, 0], lon_all[:, -1]])
        step = max(1, min(tny, tnx) // 200)
        ilat = lat_all[::step, ::step]
        ilon = lon_all[::step, ::step]
        del lat_all, lon_all

        tx, ty = lcc_forward(blat, blon, proj)
        k = float(np.max(map_factor(blat, proj)))          # >= true distance everywhere
        buf = args.buffer_km * 1000.0 * k
        want = dict(x0=tx.min() - buf, x1=tx.max() + buf, y0=ty.min() - buf, y1=ty.max() + buf)

        x_start = int(max(0, np.searchsorted(x, want["x0"], side="right") - 1))
        x_stop = int(min(nx, np.searchsorted(x, want["x1"], side="left") + 1))
        y_start = int(max(0, np.searchsorted(y, want["y0"], side="right") - 1))
        y_stop = int(min(ny, np.searchsorted(y, want["y1"], side="left") + 1))

        # ---- coverage of the target by NORA3
        gx, gy = lcc_forward(ilat, ilon, proj)
        inside = (gx >= x[0]) & (gx <= x[-1]) & (gy >= y[0]) & (gy <= y[-1])
        coverage = float(inside.mean())

        corners = {}
        for name, (j, i) in {"SW": (y_start, x_start), "SE": (y_start, x_stop - 1),
                             "NW": (y_stop - 1, x_start), "NE": (y_stop - 1, x_stop - 1)}.items():
            corners[name] = [round(float(ds.variables["latitude"][j, i]), 3),
                             round(float(ds.variables["longitude"][j, i]), 3)]

    # actual buffer (grid km) on each side after clipping to NORA3
    side_km = {
        "west": (tx.min() - (x[x_start] - dx / 2)) / 1000.0 / k,
        "east": ((x[x_stop - 1] + dx / 2) - tx.max()) / 1000.0 / k,
        "south": (ty.min() - (y[y_start] - dy / 2)) / 1000.0 / k,
        "north": ((y[y_stop - 1] + dy / 2) - ty.max()) / 1000.0 / k,
    }
    cny, cnx = y_stop - y_start, x_stop - x_start
    result = {
        "target": args.target,
        "target_shape": [int(tny), int(tnx)],
        "buffer_km_requested": args.buffer_km,
        "buffer_km_actual": {s: round(float(v), 1) for s, v in side_km.items()},
        "target_coverage_by_nora3": round(coverage, 4),
        "y_start": y_start, "y_stop": y_stop, "x_start": x_start, "x_stop": x_stop,
        "shape": [cny, cnx],
        "nora3_ny": int(ny), "nora3_nx": int(nx),
        "x_first": float(x[x_start]), "y_first": float(y[y_start]),
        "corners_lat_lon": corners,
        "fraction_of_nora3_grid": round(cny * cnx / (ny * nx), 4),
        "nora3_reference": Path(ref).name,
        "projection": {k_: (v.tolist() if hasattr(v, "tolist") else v) for k_, v in proj_attrs.items()},
        "created": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ}",
    }

    print(f"target          : {args.target}  ({tny} x {tnx})")
    print(f"NORA3 covers    : {100 * coverage:.1f} % of the target domain")
    print(f"crop            : y[{y_start}:{y_stop}] x[{x_start}:{x_stop}]  -> {cny} x {cnx} points "
          f"({100 * result['fraction_of_nora3_grid']:.1f} % of the full NORA3 grid)")
    print("buffer (km)     : " + ", ".join(f"{s} {v:.0f}" for s, v in side_km.items())
          + f"   (requested {args.buffer_km:.0f}; negative = target extends beyond NORA3)")
    print("crop corners    : " + ", ".join(f"{k_} {v[0]:.2f}N {v[1]:.2f}E" for k_, v in corners.items()))
    if args.dry_run:
        print("dry run: nothing written")
    else:
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Sub-domain (crop) of the NORA3 grid.

The crop is a rectangle of grid indices stored in `domain.json` in the
repository root (created with scripts/make_domain.py). All reading goes
through `slices()`, so the whole chain (fields, winds, grid, invariant file)
uses the same rectangle.

Environment variable NORA3_6H_DOMAIN overrides the file:
    NORA3_6H_DOMAIN=/path/to/other.json   use another domain file
    NORA3_6H_DOMAIN=none                  full NORA3 grid
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

DEFAULT_FILE = Path(__file__).resolve().parents[1] / "domain.json"


def domain_file() -> Path | None:
    env = os.environ.get("NORA3_6H_DOMAIN")
    if env:
        return None if env.lower() in ("none", "full") else Path(env)
    return DEFAULT_FILE if DEFAULT_FILE.exists() else None


@lru_cache(maxsize=None)
def load() -> dict | None:
    f = domain_file()
    if f is None:
        return None
    with open(f) as fh:
        d = json.load(fh)
    d["_file"] = str(f)
    return d


def slices() -> tuple[slice, slice]:
    """(y slice, x slice) of the crop; full grid if no domain is defined."""
    d = load()
    if d is None:
        return slice(None), slice(None)
    return slice(d["y_start"], d["y_stop"]), slice(d["x_start"], d["x_stop"])


def describe() -> str:
    d = load()
    if d is None:
        return "full NORA3 grid"
    return (f"crop y[{d['y_start']}:{d['y_stop']}] x[{d['x_start']}:{d['x_stop']}] "
            f"({d['y_stop'] - d['y_start']} x {d['x_stop'] - d['x_start']}) from {d['_file']}")


def check_grid(ds) -> None:
    """Stop if a source file's grid does not match the one the crop was made for."""
    d = load()
    if d is None:
        return
    x = ds.variables["x"]
    y = ds.variables["y"]
    if (len(x) != d["nora3_nx"] or len(y) != d["nora3_ny"]
            or abs(float(x[d["x_start"]]) - d["x_first"]) > 1.0
            or abs(float(y[d["y_start"]]) - d["y_first"]) > 1.0):
        raise RuntimeError(f"NORA3 grid in {ds.filepath()} does not match {d['_file']}")


# --------------------------------------------------------------------------- projection
def lcc_forward(lat, lon, proj) -> tuple[np.ndarray, np.ndarray]:
    """Spherical Lambert conformal conic: lat/lon (deg) -> x/y (m) of the NORA3 grid.

    `proj` is the projection_lambert variable (or a dict with its attributes).
    """
    g = (lambda k: proj[k]) if isinstance(proj, dict) else (lambda k: proj.getncattr(k))
    sp = np.atleast_1d(g("standard_parallel")).astype(float)
    p1, p2 = np.radians(sp[0]), np.radians(sp[-1])
    p0 = np.radians(float(g("latitude_of_projection_origin")))
    lam0 = np.radians(float(g("longitude_of_central_meridian")))
    R = float(g("earth_radius"))
    t = lambda p: np.tan(np.pi / 4 + p / 2)  # noqa: E731
    if np.isclose(p1, p2):
        n = np.sin(p1)
    else:
        n = np.log(np.cos(p1) / np.cos(p2)) / np.log(t(p2) / t(p1))
    F = np.cos(p1) * t(p1) ** n / n
    rho = R * F / t(np.radians(np.asarray(lat, dtype=float))) ** n
    rho0 = R * F / t(p0) ** n
    dlam = (np.radians(np.asarray(lon, dtype=float)) - lam0 + np.pi) % (2 * np.pi) - np.pi
    theta = n * dlam
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)

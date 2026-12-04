"""Rotation of grid-relative NORA3 winds to true eastward/northward components.

NORA3 stores `x_wind` / `y_wind`: components along the x and y axes of the
Lambert conformal grid. These axes are NOT aligned with east/north; the angle
grows with distance from the central meridian (about 48 deg at Oslo, more
than 90 deg at the eastern edge of the domain).

Convention used here (same as ERA5 and standard meteorology):
    u > 0  : wind blowing towards the east
    v > 0  : wind blowing towards the north
    wind direction = direction the wind blows FROM, clockwise from true north.

Let `beta` be the bearing of the grid +y axis, i.e. the angle measured
clockwise from true north to the grid +y direction. Then the grid +x axis has
bearing beta + 90 deg and

    u =  x * cos(beta) + y * sin(beta)
    v = -x * sin(beta) + y * cos(beta)
"""
from __future__ import annotations

import numpy as np


def bearing_from_latlon(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Bearing (deg, clockwise from true north) of the grid +y axis.

    Computed from the 2-D latitude/longitude fields with central differences
    along y. Independent of any projection formula.
    """
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    dlat = np.gradient(lat, axis=0)
    dlon = np.gradient(lon, axis=0)
    dlon = (dlon + 180.0) % 360.0 - 180.0
    dx_east = dlon * np.cos(np.radians(lat))
    return np.degrees(np.arctan2(dx_east, dlat))


def bearing_lcc(lon: np.ndarray, lon0: float, lat1: float, lat2: float) -> np.ndarray:
    """Analytic bearing (deg) of the grid +y axis for a Lambert conformal conic grid."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    if np.isclose(lat1, lat2):
        n = np.sin(p1)
    else:
        n = np.log(np.cos(p1) / np.cos(p2)) / np.log(
            np.tan(np.pi / 4 + p2 / 2) / np.tan(np.pi / 4 + p1 / 2))
    dlon = (np.asarray(lon, dtype=np.float64) - lon0 + 180.0) % 360.0 - 180.0
    return n * dlon


class Rotation:
    """Precomputed sin/cos of the grid bearing for one grid."""

    def __init__(self, beta_deg: np.ndarray):
        b = np.radians(np.asarray(beta_deg, dtype=np.float64))
        self.beta_deg = np.asarray(beta_deg, dtype=np.float32)
        self.sin = np.sin(b).astype(np.float32)
        self.cos = np.cos(b).astype(np.float32)

    def to_earth(self, x: np.ndarray, y: np.ndarray):
        """Grid-relative (x, y) -> (u eastward, v northward). Works on (...,ny,nx)."""
        u = x * self.cos + y * self.sin
        v = -x * self.sin + y * self.cos
        return u.astype(np.float32), v.astype(np.float32)


def rotation_from_dataset(ds, max_diff_deg: float = 0.1) -> Rotation:
    """Build the rotation from an open NORA3 file and cross-check two methods.

    The analytic LCC formula (from the `projection_lambert` attributes) is used;
    it is checked against the purely geometric estimate from lat/lon. A
    mismatch stops the program instead of silently writing wrong winds.
    """
    lat = ds.variables["latitude"][:]
    lon = ds.variables["longitude"][:]
    beta_geo = bearing_from_latlon(lat, lon)
    proj = ds.variables["projection_lambert"]
    sp = np.atleast_1d(proj.standard_parallel)
    lat1, lat2 = float(sp[0]), float(sp[-1])
    beta = bearing_lcc(lon, float(proj.longitude_of_central_meridian), lat1, lat2)
    # compare away from the first/last row, where np.gradient is one-sided
    diff = np.abs((beta - beta_geo + 180.0) % 360.0 - 180.0)[1:-1]
    if np.nanmax(diff) > max_diff_deg:
        raise RuntimeError(
            f"Grid bearing from LCC formula and from lat/lon disagree by up to "
            f"{np.nanmax(diff):.3f} deg; refusing to rotate winds.")
    from . import domain
    ys, xs = domain.slices()
    return Rotation(beta[ys, xs])


def speed_direction(u: np.ndarray, v: np.ndarray):
    """Wind speed and meteorological direction (FROM, deg clockwise from north)."""
    speed = np.hypot(u, v)
    direction = np.degrees(np.arctan2(-u, -v)) % 360.0
    return speed.astype(np.float32), direction.astype(np.float32)


def uv_from_speed_direction(speed: np.ndarray, direction: np.ndarray):
    """Inverse of speed_direction (meteorological convention)."""
    d = np.radians(direction)
    return -speed * np.sin(d), -speed * np.cos(d)

"""Write 6-hourly and invariant netCDF files (CF-style, compressed, atomic)."""
from __future__ import annotations

import datetime as dt
import os
import socket
from pathlib import Path

import netCDF4
import numpy as np

from . import __version__
from . import config as C
from . import domain
from .compress import bitround


class Grid:
    """Grid description copied from a NORA3 source file."""

    def __init__(self, ds):
        domain.check_grid(ds)
        ys, xs = domain.slices()
        self.x = np.asarray(ds.variables["x"][xs], dtype=np.float32)
        self.y = np.asarray(ds.variables["y"][ys], dtype=np.float32)
        self.x_attrs = {a: ds.variables["x"].getncattr(a) for a in ds.variables["x"].ncattrs()}
        self.y_attrs = {a: ds.variables["y"].getncattr(a) for a in ds.variables["y"].ncattrs()}
        p = ds.variables["projection_lambert"]
        self.proj_attrs = {a: p.getncattr(a) for a in p.ncattrs()}

    @property
    def shape(self):
        return (self.y.size, self.x.size)


def _hours_since_ref(t: dt.datetime) -> float:
    return (t - C.TIME_REF).total_seconds() / 3600.0


def _common(ds, grid: Grid, title: str, extra: dict):
    ds.createDimension("y", grid.y.size)
    ds.createDimension("x", grid.x.size)
    for name, vals, attrs in (("x", grid.x, grid.x_attrs), ("y", grid.y, grid.y_attrs)):
        v = ds.createVariable(name, "f4", (name,))
        v[:] = vals
        for k, a in attrs.items():
            if k != "_FillValue":
                v.setncattr(k, a)
    p = ds.createVariable("projection_lambert", "i4")
    for k, a in grid.proj_attrs.items():
        p.setncattr(k, a)
    ds.setncatts({
        "Conventions": "CF-1.8",
        "title": title,
        "source": "NORA3 (HARMONIE-AROME 3 km hindcast, MET Norway), fc*_fp.nc files",
        "references": "NORA3: doi:10.1175/JAMC-D-21-0029.1, doi:10.1175/JAMC-D-22-0005.1",
        "license": "https://www.met.no/en/free-meteorological-data/Licensing-and-crediting",
        "wind_convention": "u/v are true eastward/northward components (positive towards east/north), "
                           "rotated from the NORA3 grid-relative x_wind/y_wind; wind direction is the "
                           "direction the wind blows FROM, clockwise from true north (ERA5 convention).",
        "latitude_longitude": f"2-D latitude/longitude are in {C.INVARIANT_NAME}",
        "domain": domain.describe(),
        "software": f"nora3_6h {__version__}",
        "history": f"{dt.datetime.utcnow():%Y-%m-%dT%H:%M:%SZ} created on {socket.gethostname()} by nora3_6h",
        **extra,
    })


def _time(ds, valid: dt.datetime):
    ds.createDimension("time", None)
    t = ds.createVariable("time", "f8", ("time",))
    t.setncatts({"units": C.TIME_UNITS, "calendar": "standard", "standard_name": "time",
                 "long_name": "valid time (end of the 6-hour window for aggregated variables)"})
    t[0] = _hours_since_ref(valid)


def _put(ds, name, data, dims, meta, complevel):
    chunks = tuple(1 if d in ("time", "pressure_level") else len(ds.dimensions[d]) for d in dims)
    v = ds.createVariable(name, "f4", dims, zlib=True, complevel=complevel, shuffle=True,
                          chunksizes=chunks, fill_value=np.float32(C.FILL_VALUE))
    for k, a in meta.items():
        if k != "keepbits":
            v.setncattr(k, a)
    v.setncattr("grid_mapping", "projection_lambert")
    v.setncattr("precision_kept_mantissa_bits", int(meta["keepbits"]))
    arr = bitround(data, int(meta["keepbits"]))
    v[0] = np.ma.masked_invalid(arr)


def _atomic(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + f".tmp{os.getpid()}")


TIME_ATTR = ("Aggregated variables cover the window (T-6h, T] where T is the valid time; hourly values are "
             "taken from NORA3 run T-12h (leads +7..+9) and run T-6h (leads +4..+6); accumulated variables are "
             "de-accumulated as [acc(+9)-acc(+6)] of run T-12h plus [acc(+6)-acc(+3)] of run T-6h. "
             "Instantaneous variables are valid at T (run T-6h, lead +6).")


def write_sfc(path: Path, valid: dt.datetime, fields: dict, grid: Grid, sources: list,
              complevel: int = C.COMPLEVEL, var_attrs: dict | None = None):
    """var_attrs: extra attributes per variable, e.g. {"tcc": {"source": "..."}}."""
    var_attrs = var_attrs or {}
    tmp = _atomic(path)
    extra = {"time_convention": TIME_ATTR, "source_files": " ".join(sources)}
    if "tcc" in var_attrs and var_attrs["tcc"].get("source", "").startswith("DERIVED"):
        extra["warning"] = "tcc is derived from low/medium/high cloud cover in this file (see tcc:source)"
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as ds:
        _common(ds, grid, "NORA3 6-hourly surface fields", extra)
        _time(ds, valid)
        for name, meta in C.SFC_META.items():
            _put(ds, name, fields[name], ("time", "y", "x"), {**meta, **var_attrs.get(name, {})}, complevel)
    os.replace(tmp, path)


def write_pl(path: Path, valid: dt.datetime, fields: dict, grid: Grid, sources: list,
             complevel: int = C.COMPLEVEL):
    tmp = _atomic(path)
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as ds:
        _common(ds, grid, "NORA3 6-hourly pressure-level fields (instantaneous)",
                {"time_convention": "Instantaneous values at T from NORA3 run T-6h, lead +6.",
                 "source_files": " ".join(sources)})
        _time(ds, valid)
        ds.createDimension("pressure_level", len(C.PRESSURE_LEVELS))
        lev = ds.createVariable("pressure_level", "f4", ("pressure_level",))
        lev.setncatts({"units": "hPa", "standard_name": "air_pressure", "long_name": "pressure",
                       "positive": "down"})
        lev[:] = np.asarray(C.PRESSURE_LEVELS, dtype=np.float32)
        for name, meta in C.PL_META.items():
            _put(ds, name, fields[name], ("time", "pressure_level", "y", "x"),
                 {**meta, "cell_methods": "time: point"}, complevel)
    os.replace(tmp, path)


def write_invariant(path: Path, grid: Grid, lat, lon, fields: dict, metas: dict, source: str):
    tmp = _atomic(path)
    with netCDF4.Dataset(tmp, "w", format="NETCDF4") as ds:
        _common(ds, grid, "NORA3 invariant fields for the 6-hourly archive", {"source_files": source})
        for name, arr, attrs in (("latitude", lat, {"units": "degree_north", "standard_name": "latitude"}),
                                 ("longitude", lon, {"units": "degree_east", "standard_name": "longitude"})):
            v = ds.createVariable(name, "f8", ("y", "x"), zlib=True, complevel=4)
            v.setncatts(attrs)
            v[:] = arr
        for name, arr in fields.items():
            v = ds.createVariable(name, "f4", ("y", "x"), zlib=True, complevel=4, shuffle=True,
                                  fill_value=np.float32(C.FILL_VALUE))
            v.setncatts({**metas[name], "grid_mapping": "projection_lambert",
                         "coordinates": "latitude longitude"})
            v[:] = np.ma.masked_invalid(np.asarray(arr, dtype=np.float32))
    os.replace(tmp, path)

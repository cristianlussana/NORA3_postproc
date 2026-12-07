"""Write small synthetic files with the NORA3 'fp'/'sfx' layout for testing.

The fields are simple, known functions of run and lead time, so the 6-hourly
results can be checked exactly. Winds are created from known TRUE east/north
components and converted to grid-relative x/y with an independent method
(pyproj, projecting a point a little to the north), so the rotation in the
package is tested against something it does not share code with.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import netCDF4
import numpy as np
from pyproj import Transformer

PROJ4 = "+proj=lcc +lat_0=66.3 +lon_0=-42 +lat_1=66.3 +lat_2=66.3 +no_defs +R=6.371e+06"
import os

if os.environ.get("NORA3_FAKE_FULLSIZE"):   # real NORA3 grid size (for memory/timing tests)
    NX, NY = 889, 1489
    X = 778360.9 + 3000.0 * np.arange(NX)
    Y = -1270477.0 + 3000.0 * np.arange(NY)
else:
    NX, NY = 46, 45
    X = 778360.9 + 60000.0 * np.arange(NX)
    Y = -1270477.0 + 30000.0 * np.arange(NY)
REF = dt.datetime(2020, 1, 1)
PLEV = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 800, 850, 900, 925, 950, 1000]
H3 = [0, 20, 50, 100, 250, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000]


def grid():
    xx, yy = np.meshgrid(X, Y)
    inv = Transformer.from_crs(PROJ4, "EPSG:4326", always_xy=True)
    lon, lat = inv.transform(xx, yy)
    # independent grid bearing: where does true north point in grid coordinates?
    fwd = Transformer.from_crs("EPSG:4326", PROJ4, always_xy=True)
    x2, y2 = fwd.transform(lon, lat + 0.01)
    theta = np.degrees(np.arctan2(x2 - xx, y2 - yy))  # true north, clockwise from grid +y
    beta = -theta                                      # grid +y, clockwise from true north
    return lat, lon, beta


LAT, LON, BETA = grid()
JJ, II = np.meshgrid(np.arange(NY), np.arange(NX), indexing="ij")


def hours(t):
    return (t - REF).total_seconds() / 3600.0


def true_wind(vh, scale=1.0):
    u = scale * (4.0 + 0.05 * vh + 0.1 * II - 0.05 * JJ)
    v = scale * (-3.0 + 0.03 * vh + 0.08 * JJ - 0.02 * II)
    return u, v


def to_grid(u, v):
    b = np.radians(BETA)
    # inverse of u = x cos b + y sin b, v = -x sin b + y cos b
    return u * np.cos(b) - v * np.sin(b), u * np.sin(b) + v * np.cos(b)


def rate(run, k=1.0):
    """per-hour rate, different for each run and grid point"""
    return k * (0.2 + 0.01 * (hours(run) % 48) + 0.002 * II)


def t2m(vh):
    return 260.0 + 0.1 * vh + 0.01 * JJ


def write_fp(root: Path, run: dt.datetime, lead: int, with_tcc: bool = True):
    valid = run + dt.timedelta(hours=lead)
    vh = hours(valid)
    p = root / f"{run:%Y/%m/%d/%H}" / f"fc{run:%Y%m%d%H}_{lead:03d}_fp.nc"
    p.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(p, "w") as ds:
        ds.createDimension("time", None)
        for d, n in (("pressure0", 16), ("height_above_msl", 1), ("height0", 1), ("height1", 1),
                     ("height2", 6), ("height3", 13), ("height4", 1),
                     ("atmosphere_as_single_layer", 1), ("top_of_atmosphere", 1), ("x", NX), ("y", NY)):
            ds.createDimension(d, n)
        ds.createVariable("time", "f8", ("time",))[0] = (valid - dt.datetime(1970, 1, 1)).total_seconds()
        ds.createVariable("pressure0", "f4", ("pressure0",))[:] = PLEV
        for d, v in (("height_above_msl", [0]), ("height0", [0]), ("height1", [2]), ("height4", [10]),
                     ("height3", H3), ("atmosphere_as_single_layer", [0])):
            ds.createVariable(d, "f4", (d,))[:] = v
        pr = ds.createVariable("projection_lambert", "i4")
        pr.setncatts({"grid_mapping_name": "lambert_conformal_conic", "standard_parallel": [66.3, 66.3],
                      "longitude_of_central_meridian": -42.0, "latitude_of_projection_origin": 66.3,
                      "earth_radius": 6371000.0, "proj4": PROJ4})
        ds.createVariable("x", "f4", ("x",))[:] = X
        ds.createVariable("y", "f4", ("y",))[:] = Y
        ds.variables["x"].setncatts({"units": "m", "standard_name": "projection_x_coordinate"})
        ds.variables["y"].setncatts({"units": "m", "standard_name": "projection_y_coordinate"})
        ds.createVariable("latitude", "f8", ("y", "x"))[:] = LAT
        ds.createVariable("longitude", "f8", ("y", "x"))[:] = LON

        def put(name, data, lev="height0"):
            v = ds.createVariable(name, "f4", ("time", lev, "y", "x"), fill_value=np.float32(9.96921e36))
            v[0, 0] = data

        put("surface_geopotential", 9.81 * 10.0 * II)
        put("air_temperature_2m", t2m(vh), "height1")
        put("air_temperature_max", t2m(vh) + 1.0, "height1")
        put("air_temperature_min", t2m(vh) - 1.0, "height1")
        put("specific_humidity_2m", 0.004 + 0.0001 * JJ, "height1")
        gu, gv = true_wind(vh, 2.0)
        gx, gy = to_grid(gu, gv)
        put("x_wind_gust_10m", gx, "height4")
        put("y_wind_gust_10m", gy, "height4")
        u, v = true_wind(vh)
        x, y = to_grid(u, v)
        put("x_wind_10m", x, "height4")
        put("y_wind_10m", y, "height4")
        put("wind_speed", np.hypot(u, v), "height4")
        put("wind_direction", np.degrees(np.arctan2(-u, -v)) % 360.0, "height4")
        if with_tcc:   # missing in some NORA3 periods (2010-08 .. 2012-01)
            cl = ds.createVariable("cloud_area_fraction", "f4", ("time", "height3", "y", "x"))
            cl[0] = np.full((13, NY, NX), 0.2)
            cl[0, 0] = 0.7
        put("low_type_cloud_area_fraction", np.full((NY, NX), 0.3))
        put("medium_type_cloud_area_fraction", np.full((NY, NX), 0.2))
        put("high_type_cloud_area_fraction", np.full((NY, NX), 0.4))
        put("precipitation_amount_acc", rate(run) * lead)
        put("snowfall_amount_acc", rate(run, 0.3) * lead)
        put("integral_of_surface_downwelling_shortwave_flux_in_air_wrt_time", rate(run, 3600.0 * 100) * lead)
        put("integral_of_surface_downwelling_longwave_flux_in_air_wrt_time", rate(run, 3600.0 * 300) * lead)
        put("water_evaporation_amount", -rate(run, 0.05) * lead)
        put("surface_snow_sublimation_amount_acc", -rate(run, 0.01) * lead)
        put("air_pressure_at_sea_level", 101000.0 + vh + 10.0 * JJ, "height_above_msl")
        put("surface_air_pressure", 100000.0 + vh, "height0")
        put("lwe_thickness_of_atmosphere_mass_content_of_water_vapor", 0.01 + 0.0001 * II,
            "atmosphere_as_single_layer")
        put("liquid_water_content_of_surface_snow", 5.0 + 0.1 * II)

        def put_pl(name, data, scale):
            v = ds.createVariable(name, "i4", ("time", "pressure0", "y", "x"), fill_value=-2147483647)
            v.scale_factor = scale
            v[0] = data

        lv = np.asarray(PLEV, dtype=float)[:, None, None]
        put_pl("air_temperature_pl", 200.0 + 0.08 * lv + 0.0 * II, 0.001)
        put_pl("geopotential_pl", 9.81 * (10000.0 - 9.5 * lv) + 0.0 * II, 0.001)
        put_pl("relative_humidity_pl", 0.5 + 0.0003 * lv + 0.0 * II, 0.0001)
        put_pl("upward_air_velocity_pl", 0.01 * (lv / 1000.0) + 0.0 * II, 0.0001)
        up = np.stack([true_wind(vh, 1.0 + k / 10.0)[0] for k in range(16)])
        vp = np.stack([true_wind(vh, 1.0 + k / 10.0)[1] for k in range(16)])
        xp, yp = to_grid(up, vp)
        put_pl("x_wind_pl", xp, 0.001)
        put_pl("y_wind_pl", yp, 0.001)


def write_sfx(root: Path, run: dt.datetime, lead: int):
    p = root / f"{run:%Y/%m/%d/%H}" / f"fc{run:%Y%m%d%H}_{lead:03d}_sfx.nc"
    with netCDF4.Dataset(p, "w") as ds:
        ds.createDimension("time", None)
        ds.createDimension("grib1_vLevel102", 1)
        ds.createDimension("x", NX)
        ds.createDimension("y", NY)
        v = ds.createVariable("SST", "i2", ("time", "grib1_vLevel102", "y", "x"), fill_value=np.int16(-32767))
        v.scale_factor, v.add_offset = 0.002, 273.15
        land = (LAT > 55) & (LON > 0)
        v[0, 0] = np.ma.masked_where(land, np.full((NY, NX), 280.0))


def make(root: Path, runs, leads=range(3, 10), no_tcc_runs=()):
    for run in runs:
        for lead in leads:
            write_fp(root, run, lead, with_tcc=run not in no_tcc_runs)
        write_sfx(root, run, 6)

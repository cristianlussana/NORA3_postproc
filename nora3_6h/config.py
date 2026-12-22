"""Configuration: paths, variable selection, metadata and precision.

Everything that defines *what* ends up in the archive lives here, so that the
processing code does not need to change if a variable is added or dropped.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

# --------------------------------------------------------------------------- paths
SRC_ROOT = "/lustre/storeB/project/fou/om/WINDSURFER/HM40h12/netcdf"
OUT_ROOT = "/lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly"
DAILY_ROOT = "/lustre/storeB/project/metkl/klinogrid/archive/nora3/daily"
ZARR_ROOT = "/lustre/storeB/project/metkl/klinogrid/archive/nora3/zarr"
MONTHLY_ROOT = "/lustre/storeB/project/metkl/klinogrid/archive/nora3/monthly"

# Monthly files (scripts/make_monthly.py, package climagg). 1961-01 is left out: the daily
# 0606/1818 datasets start on 1961-01-02, and a month with NaN fields must not reach training.
MONTHLY_FIRST = "1961-02"
MONTHLY_LAST = "2026-10"           # last complete month of the daily datasets

# Zarr (anemoi) datasets of the daily data, one store per definition and decade
ZARR_VERSION = "v1"
ZARR_FIRST_YEAR = 1961             # decades 1961-1970, 1971-1980, ..., 2021-2030
ZARR_LAST_DAY = "2026-10-31"       # last day in the daily datasets (move on when NORA3 grows)
ZARR_STATS_END = "2025-12-31"      # normalisation statistics: all days up to here (1961-2025)
ZARR_SHARD_DATES = 10              # dates per shard file in the final Zarr v3 stores
ZARR_FORCINGS = ["cos_julian_day", "sin_julian_day", "cos_latitude", "sin_latitude",
                 "cos_longitude", "sin_longitude"]


def fp_path(src_root: str | Path, init: dt.datetime, lead: int) -> Path:
    """NORA3 'fp' file for forecast run `init` and lead time `lead` (hours)."""
    return Path(src_root) / f"{init:%Y/%m/%d/%H}" / f"fc{init:%Y%m%d%H}_{lead:03d}_fp.nc"


def sfx_path(src_root: str | Path, init: dt.datetime, lead: int) -> Path:
    """NORA3 SURFEX file for forecast run `init` and lead time `lead` (hours)."""
    return Path(src_root) / f"{init:%Y/%m/%d/%H}" / f"fc{init:%Y%m%d%H}_{lead:03d}_sfx.nc"


def out_path(out_root: str | Path, kind: str, valid: dt.datetime) -> Path:
    """Output file for kind 'sfc' or 'pl' at valid time `valid`."""
    return Path(out_root) / kind / f"{valid:%Y/%m}" / f"nora3_{kind}_{valid:%Y%m%d%H}.nc"


INVARIANT_NAME = "nora3_invariant.nc"

# --------------------------------------------------------------------------- time
# A 6-hourly step valid at T covers the period (T-6h, T]. NORA3 runs start every
# 6 h and we only use lead times +4..+9 (+3 only as the start value for
# de-accumulation). Hence:
#   run A = T-12h, leads +7,+8,+9  -> hours T-5, T-4, T-3
#   run B = T-6h,  leads +4,+5,+6  -> hours T-2, T-1, T
# Instantaneous fields at T come from run B, lead +6.
RUN_A_OFFSET_H = 12
RUN_B_OFFSET_H = 6
RUN_A_LEADS = (6, 9)  # (start value for de-accumulation, last lead)
RUN_B_LEADS = (3, 6)
STEP_HOURS = (0, 6, 12, 18)
TIME_UNITS = "hours since 1961-01-01 00:00:00"
TIME_REF = dt.datetime(1961, 1, 1)

# --------------------------------------------------------------------------- source variables
SRC_T2M = "air_temperature_2m"
SRC_TMAX = "air_temperature_max"      # max over the last hour
SRC_TMIN = "air_temperature_min"      # min over the last hour
SRC_GUST_X = "x_wind_gust_10m"
SRC_GUST_Y = "y_wind_gust_10m"
SRC_U10_X = "x_wind_10m"              # along the Lambert grid x axis (NOT eastward)
SRC_U10_Y = "y_wind_10m"              # along the Lambert grid y axis (NOT northward)
SRC_WS10 = "wind_speed"               # used only to check the wind rotation
SRC_WD10 = "wind_direction"           # used only to check the wind rotation
SRC_CLOUD = "cloud_area_fraction"     # 13 heights; total cloud cover is at height 0
TCC_HEIGHT = 0.0
# Some periods (e.g. 2010-08 .. 2012-01) have no cloud_area_fraction in the fp
# files. Total cloud cover is then derived from low/medium/high cloud cover:
#   "random": 1 - (1-L)(1-M)(1-H)   (random overlap between the three layers)
#   "max":    max(L, M, H)          (maximum overlap)
# Choose with scripts/compare_tcc.py on periods where both are available.
SRC_CLOUD_LMH = ("low_type_cloud_area_fraction", "medium_type_cloud_area_fraction",
                 "high_type_cloud_area_fraction")
TCC_FALLBACK_METHOD = "random"

# out name -> (source variable accumulated from forecast start, clip negatives to 0)
ACCUMULATED = {
    "tp": ("precipitation_amount_acc", True),
    "sf": ("snowfall_amount_acc", True),
    "ssrd": ("integral_of_surface_downwelling_shortwave_flux_in_air_wrt_time", True),
    "strd": ("integral_of_surface_downwelling_longwave_flux_in_air_wrt_time", True),
    "e": ("water_evaporation_amount", False),             # can be negative (dew)
    "es": ("surface_snow_sublimation_amount_acc", False),  # can be negative (deposition)
}

# out name -> source variable, value at T (run B, lead +6)
INSTANT = {
    "msl": "air_pressure_at_sea_level",
    "sp": "surface_air_pressure",
    "q2m": "specific_humidity_2m",
    "tcwv": "lwe_thickness_of_atmosphere_mass_content_of_water_vapor",
    "sd": "liquid_water_content_of_surface_snow",
}

PRESSURE_LEVELS = (500.0, 700.0, 850.0, 925.0)  # hPa
PL_SCALAR = {  # out name -> source variable
    "z": "geopotential_pl",
    "t": "air_temperature_pl",
    "r": "relative_humidity_pl",
    "w": "upward_air_velocity_pl",
}
SRC_UPL_X = "x_wind_pl"
SRC_UPL_Y = "y_wind_pl"

# --------------------------------------------------------------------------- checks
# RMS difference (m/s) allowed between our rotated u10/v10 and u/v derived from
# NORA3's own wind_speed/wind_direction. Exceeding it stops the job.
WIND_CHECK_RMS_MAX = 0.25
# Negative values of de-accumulated fields more negative than this are reported.
ACC_NEG_REPORT = -0.01

# --------------------------------------------------------------------------- output metadata
# keepbits: number of float32 mantissa bits kept (BitRound, relative precision
# 2**-keepbits). 23 = lossless. Zeros stay exactly zero.
_W = "time: point"
SFC_META = {
    "t2m":   dict(units="K", long_name="2 metre temperature, mean over the 6 hourly values T-5h..T",
                  standard_name="air_temperature", cell_methods="time: mean (interval: 1 hour)", keepbits=14),
    "mx2t":  dict(units="K", long_name="Maximum 2 metre temperature in (T-6h, T]",
                  standard_name="air_temperature", cell_methods="time: maximum", keepbits=14),
    "mn2t":  dict(units="K", long_name="Minimum 2 metre temperature in (T-6h, T]",
                  standard_name="air_temperature", cell_methods="time: minimum", keepbits=14),
    "fg10":  dict(units="m s-1", long_name="Maximum 10 metre wind gust in (T-6h, T]",
                  standard_name="wind_speed_of_gust", cell_methods="time: maximum", keepbits=12),
    "tp":    dict(units="kg m-2", long_name="Total precipitation in (T-6h, T]",
                  standard_name="precipitation_amount", cell_methods="time: sum", keepbits=12),
    "sf":    dict(units="kg m-2", long_name="Solid precipitation (snow+graupel+hail) in (T-6h, T]",
                  standard_name="snowfall_amount", cell_methods="time: sum", keepbits=12),
    "ssrd":  dict(units="J m-2", long_name="Surface downwelling shortwave radiation in (T-6h, T]",
                  standard_name="integral_wrt_time_of_surface_downwelling_shortwave_flux_in_air",
                  cell_methods="time: sum", keepbits=12),
    "strd":  dict(units="J m-2", long_name="Surface downwelling longwave radiation in (T-6h, T]",
                  standard_name="integral_wrt_time_of_surface_downwelling_longwave_flux_in_air",
                  cell_methods="time: sum", keepbits=12),
    "e":     dict(units="kg m-2", long_name="Water evaporation amount in (T-6h, T], NORA3 sign convention",
                  standard_name="water_evaporation_amount", cell_methods="time: sum", keepbits=12),
    "es":    dict(units="kg m-2", long_name="Snow sublimation amount in (T-6h, T], NORA3 sign convention",
                  standard_name="surface_snow_sublimation_amount", cell_methods="time: sum", keepbits=12),
    "msl":   dict(units="Pa", long_name="Mean sea level pressure",
                  standard_name="air_pressure_at_mean_sea_level", cell_methods=_W, keepbits=16),
    "sp":    dict(units="Pa", long_name="Surface pressure",
                  standard_name="surface_air_pressure", cell_methods=_W, keepbits=16),
    "q2m":   dict(units="kg kg-1", long_name="2 metre specific humidity",
                  standard_name="specific_humidity", cell_methods=_W, keepbits=12),
    "tcc":   dict(units="1", long_name="Total cloud cover",
                  standard_name="cloud_area_fraction", cell_methods=_W, keepbits=12),
    "tcwv":  dict(units="kg m-2", long_name="Total column water vapour (precipitable water). NORA3 "
                  "metadata gives units 'm', but the values are kg m-2 (= mm)",
                  standard_name="atmosphere_mass_content_of_water_vapor",
                  cell_methods=_W, keepbits=12),
    "sd":    dict(units="kg m-2", long_name="Snow water equivalent",
                  standard_name="surface_snow_amount", cell_methods=_W, keepbits=12),
    "u10":   dict(units="m s-1", long_name="10 metre eastward wind (positive towards east)",
                  standard_name="eastward_wind", cell_methods=_W, keepbits=12),
    "v10":   dict(units="m s-1", long_name="10 metre northward wind (positive towards north)",
                  standard_name="northward_wind", cell_methods=_W, keepbits=12),
    "si10":  dict(units="m s-1", long_name="10 metre wind speed",
                  standard_name="wind_speed", cell_methods=_W, keepbits=12),
    "wdir10": dict(units="degree", long_name="10 metre wind direction, direction the wind blows FROM, "
                   "clockwise from true north (0=N, 90=E)",
                   standard_name="wind_from_direction", cell_methods=_W, keepbits=12),
}

PL_META = {
    "z": dict(units="m2 s-2", long_name="Geopotential", standard_name="geopotential", keepbits=14),
    "t": dict(units="K", long_name="Air temperature", standard_name="air_temperature", keepbits=14),
    "r": dict(units="1", long_name="Relative humidity (fraction)", standard_name="relative_humidity",
              keepbits=12),
    "u": dict(units="m s-1", long_name="Eastward wind (positive towards east)", standard_name="eastward_wind",
              keepbits=12),
    "v": dict(units="m s-1", long_name="Northward wind (positive towards north)", standard_name="northward_wind",
              keepbits=12),
    "w": dict(units="m s-1", long_name="Upward air velocity (positive upwards)", standard_name="upward_air_velocity",
              keepbits=12),
}

FILL_VALUE = 9.96921e36  # same as NORA3
COMPLEVEL = 4

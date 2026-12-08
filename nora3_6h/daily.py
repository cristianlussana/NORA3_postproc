"""Daily aggregation of the 6-hourly archive for three day definitions.

Each 6-hourly file valid at T covers (T-6h, T]. A day definition is a 24-hour
window (start, end] with start/end on 00/06/12/18 UTC; it contains five
6-hourly time stamps s0 = start, s1 = start+6h, ..., s4 = end.

  definition  label  window for day D           convention
  0606        end    (D-1 06 UTC, D 06 UTC]     MET Norway / Frost / seNorge
  1818        end    (D-1 18 UTC, D 18 UTC]     MET Norway / Frost
  0000        start  (D 00 UTC,   D+1 00 UTC]   calendar day D

Aggregation rules
  sum    sum of s1..s4                 (6-hour sums; s0 lies before the window)
  mean4  mean of s1..s4                (6-hour means of hourly values -> 24 h mean)
  max4   max of s1..s4                 (6-hour maxima)
  min4   min of s1..s4                 (6-hour minima)
  trap   (s0/2 + s1 + s2 + s3 + s4/2)/4  instantaneous values, trapezoidal rule
  uvdir  direction of the daily (trapezoidal) mean u10, v10
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from . import config as C

H6 = dt.timedelta(hours=6)
DAY = dt.timedelta(days=1)

# definition -> (end of the window relative to D 00 UTC, label, description)
DEFINITIONS = {
    "0606": (dt.timedelta(hours=6), "end", "(D-1 06 UTC, D 06 UTC], labelled with the end date D "
             "(MET Norway/Frost convention)"),
    "1818": (dt.timedelta(hours=18), "end", "(D-1 18 UTC, D 18 UTC], labelled with the end date D "
             "(MET Norway/Frost convention)"),
    "0000": (dt.timedelta(hours=24), "start", "(D 00 UTC, D+1 00 UTC], labelled with the calendar day D "
             "it covers (start date)"),
}

SFC_RULES = {
    "t2m": "mean4", "mx2t": "max4", "mn2t": "min4", "fg10": "max4",
    "tp": "sum", "sf": "sum", "ssrd": "sum", "strd": "sum", "e": "sum", "es": "sum",
    "msl": "trap", "sp": "trap", "q2m": "trap", "tcc": "trap", "tcwv": "trap", "sd": "trap",
    "u10": "trap", "v10": "trap", "si10": "trap", "wdir10": "uvdir",
}
PL_RULES = {v: "trap" for v in C.PL_META}

CELL_METHODS = {
    "sum": "time: sum (sum of the four 6-hour sums in the day)",
    "mean4": "time: mean (mean of the four 6-hour means = mean of the 24 hourly values)",
    "max4": "time: maximum (maximum of the four 6-hour maxima)",
    "min4": "time: minimum (minimum of the four 6-hour minima)",
    "trap": "time: mean (trapezoidal rule over the five 6-hourly values at the window start, "
            "+6h, +12h, +18h and end: weights 1/8, 1/4, 1/4, 1/4, 1/8)",
    "uvdir": "time: mean (direction the daily mean wind blows FROM, from trapezoidal mean u10 and v10)",
}


def window(defn: str, day: dt.date) -> tuple[dt.datetime, dt.datetime]:
    """(start, end) of the day window."""
    end = dt.datetime(day.year, day.month, day.day) + DEFINITIONS[defn][0]
    return end - DAY, end


def stamps(defn: str, day: dt.date) -> list[dt.datetime]:
    """The five 6-hourly time stamps s0..s4 of the window."""
    start, _ = window(defn, day)
    return [start + k * H6 for k in range(5)]


def daily_path(daily_root, defn: str, kind: str, year: int, month: int) -> Path:
    return (Path(daily_root) / defn / kind / f"{year:04d}" /
            f"nora3_daily_{defn}_{kind}_{year:04d}{month:02d}.nc")


def aggregate(rule: str, values: list[np.ndarray]) -> np.ndarray:
    """Apply `rule` to the five arrays [s0, s1, s2, s3, s4] (any shape)."""
    if len(values) != 5:
        raise ValueError("need the five 6-hourly values s0..s4")
    s = values
    if rule == "sum":
        out = s[1] + s[2] + s[3] + s[4]
    elif rule == "mean4":
        out = (s[1] + s[2] + s[3] + s[4]) / 4.0
    elif rule == "max4":
        out = np.fmax(np.fmax(s[1], s[2]), np.fmax(s[3], s[4]))
    elif rule == "min4":
        out = np.fmin(np.fmin(s[1], s[2]), np.fmin(s[3], s[4]))
    elif rule == "trap":
        out = (0.5 * s[0] + s[1] + s[2] + s[3] + 0.5 * s[4]) / 4.0
    else:
        raise ValueError(f"rule {rule!r} cannot be applied to values")
    return np.asarray(out, dtype=np.float32)

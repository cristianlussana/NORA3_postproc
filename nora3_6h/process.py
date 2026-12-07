"""Build one 6-hourly step (surface and/or pressure levels) from NORA3 files."""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field
from pathlib import Path

import netCDF4
import numpy as np

from . import config as C
from . import domain
from .winds import Rotation, speed_direction, uv_from_speed_direction

log = logging.getLogger(__name__)

H = dt.timedelta(hours=1)


class MissingInput(Exception):
    """One or more NORA3 source files needed for a step do not exist."""

    def __init__(self, msg, files=()):
        super().__init__(msg)
        self.files = list(files)


# --------------------------------------------------------------------------- reading helpers
def _f32(a) -> np.ndarray:
    if np.ma.isMaskedArray(a):
        return a.astype(np.float32).filled(np.nan)
    return np.asarray(a, dtype=np.float32)


def _level_index(ds, varname: str, values) -> list[int]:
    """Indices along the 2nd dimension of `varname` matching `values`."""
    dim = ds.variables[varname].dimensions[1]
    coord = np.asarray(ds.variables[dim][:], dtype=np.float64)
    idx = []
    for v in np.atleast_1d(values):
        hit = np.where(np.isclose(coord, v))[0]
        if hit.size != 1:
            raise ValueError(f"{varname}: level {v} not found in {dim}={coord.tolist()}")
        idx.append(int(hit[0]))
    return idx


def read2d(ds, name: str, level_value: float | None = None) -> np.ndarray:
    """Read a (time, level, y, x) field at time 0 as float32 (NaN for missing)."""
    k = 0 if level_value is None else _level_index(ds, name, level_value)[0]
    ys, xs = domain.slices()
    return _f32(ds.variables[name][0, k, ys, xs])


def read_levels(ds, name: str, levels) -> np.ndarray:
    idx = _level_index(ds, name, levels)
    ys, xs = domain.slices()
    return _f32(ds.variables[name][0, idx, ys, xs])


# --------------------------------------------------------------------------- total cloud cover
TCC_SOURCE_DIRECT = f"NORA3 {C.SRC_CLOUD} at height {C.TCC_HEIGHT:g} m"


def tcc_from_layers(low, med, high, method: str = C.TCC_FALLBACK_METHOD) -> np.ndarray:
    """Total cloud cover from low/medium/high cloud cover (fractions 0..1)."""
    if method == "random":
        tcc = 1.0 - (1.0 - low) * (1.0 - med) * (1.0 - high)
    elif method == "max":
        tcc = np.fmax(np.fmax(low, med), high)
    else:
        raise ValueError(f"unknown TCC_FALLBACK_METHOD {method!r}")
    return np.clip(tcc, 0.0, 1.0).astype(np.float32)


def tcc_fallback_description(method: str = C.TCC_FALLBACK_METHOD) -> str:
    formula = {"random": "1-(1-L)(1-M)(1-H) (random overlap)", "max": "max(L,M,H) (maximum overlap)"}[method]
    return (f"DERIVED: {C.SRC_CLOUD} not in the NORA3 file; total cloud cover = {formula} "
            f"from {', '.join(C.SRC_CLOUD_LMH)}")


def read_tcc(ds) -> tuple[np.ndarray, str]:
    """Total cloud cover and a description of where it came from."""
    if C.SRC_CLOUD in ds.variables:
        return read2d(ds, C.SRC_CLOUD, C.TCC_HEIGHT), TCC_SOURCE_DIRECT
    low, med, high = (read2d(ds, n) for n in C.SRC_CLOUD_LMH)
    return tcc_from_layers(low, med, high), tcc_fallback_description()


# --------------------------------------------------------------------------- one forecast run
@dataclass
class Part:
    """Contribution of one forecast run to a 6-hourly window (3 hours)."""
    n_hours: int = 0
    t2m_sum: np.ndarray | None = None
    tmax: np.ndarray | None = None
    tmin: np.ndarray | None = None
    gust: np.ndarray | None = None
    acc: dict = field(default_factory=dict)       # de-accumulated over the part
    inst: dict = field(default_factory=dict)      # instantaneous at the last lead
    pl: dict = field(default_factory=dict)        # pressure levels at the last lead
    files: list = field(default_factory=list)


def read_part(src_root, run: dt.datetime, lead0: int, lead1: int, rot: Rotation,
              want_sfc: bool, want_inst: bool, want_pl: bool) -> Part:
    """Read leads lead0..lead1 of forecast run `run`.

    Hourly values are taken at leads lead0+1..lead1; accumulated fields are
    de-accumulated as acc(lead1) - acc(lead0).
    """
    p = Part()
    acc_start: dict = {}
    first = lead0 if want_sfc else lead1
    for lead in range(first, lead1 + 1):
        path = C.fp_path(src_root, run, lead)
        p.files.append(path.name)
        with netCDF4.Dataset(path) as ds:
            if want_sfc and lead in (lead0, lead1):
                vals = {k: read2d(ds, src) for k, (src, _) in C.ACCUMULATED.items()}
                if lead == lead0:
                    acc_start = vals
                else:
                    p.acc = {k: vals[k] - acc_start[k] for k in vals}
            if want_sfc and lead > lead0:
                t = read2d(ds, C.SRC_T2M)
                tx = read2d(ds, C.SRC_TMAX)
                tn = read2d(ds, C.SRC_TMIN)
                g = np.hypot(read2d(ds, C.SRC_GUST_X), read2d(ds, C.SRC_GUST_Y))
                if p.n_hours == 0:
                    p.t2m_sum, p.tmax, p.tmin, p.gust = t.astype(np.float64), tx, tn, g
                else:
                    p.t2m_sum += t
                    np.fmax(p.tmax, tx, out=p.tmax)
                    np.fmin(p.tmin, tn, out=p.tmin)
                    np.fmax(p.gust, g, out=p.gust)
                p.n_hours += 1
            if lead == lead1 and (want_inst or want_pl):
                p.inst.update(_read_winds_and_check(ds, rot, path))
            if lead == lead1 and want_inst:
                for k, src in C.INSTANT.items():
                    p.inst[k] = read2d(ds, src)
                p.inst["tcc"], p.inst["_tcc_source"] = read_tcc(ds)
            if lead == lead1 and want_pl:
                for k, src in C.PL_SCALAR.items():
                    p.pl[k] = read_levels(ds, src, C.PRESSURE_LEVELS)
                xw = read_levels(ds, C.SRC_UPL_X, C.PRESSURE_LEVELS)
                yw = read_levels(ds, C.SRC_UPL_Y, C.PRESSURE_LEVELS)
                p.pl["u"], p.pl["v"] = rot.to_earth(xw, yw)
                del xw, yw
    return p


def _read_winds_and_check(ds, rot: Rotation, path: Path) -> dict:
    """Rotate 10 m wind to east/north and verify against NORA3 speed/direction."""
    u10, v10 = rot.to_earth(read2d(ds, C.SRC_U10_X), read2d(ds, C.SRC_U10_Y))
    u_ref, v_ref = uv_from_speed_direction(read2d(ds, C.SRC_WS10), read2d(ds, C.SRC_WD10))
    rms = float(np.sqrt(np.nanmean((u10 - u_ref) ** 2 + (v10 - v_ref) ** 2)))
    if not rms <= C.WIND_CHECK_RMS_MAX:
        x = read2d(ds, C.SRC_U10_X)
        y = read2d(ds, C.SRC_U10_Y)
        rms_raw = float(np.sqrt(np.nanmean((x - u_ref) ** 2 + (y - v_ref) ** 2)))
        raise RuntimeError(
            f"Wind check failed for {path}: RMS |rotated u10,v10 - from wind_speed/direction| = "
            f"{rms:.3f} m/s (limit {C.WIND_CHECK_RMS_MAX}). Without rotation it would be "
            f"{rms_raw:.3f} m/s. Check the sign convention of the rotation or of wind_direction.")
    si10, wdir10 = speed_direction(u10, v10)
    return {"u10": u10, "v10": v10, "si10": si10, "wdir10": wdir10, "_wind_check_rms": rms}


# --------------------------------------------------------------------------- one 6-hourly step
def required_files(src_root, valid: dt.datetime, want_sfc: bool, want_pl: bool) -> list[Path]:
    run_a = valid - C.RUN_A_OFFSET_H * H
    run_b = valid - C.RUN_B_OFFSET_H * H
    files = []
    if want_sfc:
        files += [C.fp_path(src_root, run_a, L) for L in range(C.RUN_A_LEADS[0], C.RUN_A_LEADS[1] + 1)]
        files += [C.fp_path(src_root, run_b, L) for L in range(C.RUN_B_LEADS[0], C.RUN_B_LEADS[1] + 1)]
    elif want_pl:
        files += [C.fp_path(src_root, run_b, C.RUN_B_LEADS[1])]
    return files


@dataclass
class StepResult:
    valid: dt.datetime
    sfc: dict | None
    pl: dict | None
    source_files: list
    wind_check_rms: float
    n_negative: dict
    tcc_source: str = ""


def build_step(src_root, valid: dt.datetime, rot: Rotation,
               want_sfc: bool = True, want_pl: bool = True) -> StepResult:
    missing = [p for p in required_files(src_root, valid, want_sfc, want_pl) if not p.exists()]
    if missing:
        raise MissingInput(f"{len(missing)} file(s) missing, first: {missing[0]}", missing)

    run_a = valid - C.RUN_A_OFFSET_H * H
    run_b = valid - C.RUN_B_OFFSET_H * H
    b = read_part(src_root, run_b, *C.RUN_B_LEADS, rot,
                  want_sfc=want_sfc, want_inst=want_sfc, want_pl=want_pl)
    files = list(b.files)
    sfc = None
    n_neg = {}
    if want_sfc:
        a = read_part(src_root, run_a, *C.RUN_A_LEADS, rot,
                      want_sfc=True, want_inst=False, want_pl=False)
        files = a.files + files
        nh = a.n_hours + b.n_hours
        if nh != 6:
            raise RuntimeError(f"expected 6 hourly values, got {nh}")
        sfc = {
            "t2m": ((a.t2m_sum + b.t2m_sum) / nh).astype(np.float32),
            "mx2t": np.fmax(a.tmax, b.tmax),
            "mn2t": np.fmin(a.tmin, b.tmin),
            "fg10": np.fmax(a.gust, b.gust),
        }
        for k, (_, clip) in C.ACCUMULATED.items():
            val = a.acc[k] + b.acc[k]
            if clip:
                neg = val < C.ACC_NEG_REPORT
                n_neg[k] = int(np.count_nonzero(neg))
                np.maximum(val, 0.0, out=val, where=~np.isnan(val))
            sfc[k] = val.astype(np.float32)
        for k in C.INSTANT:
            sfc[k] = b.inst[k]
        sfc["tcc"] = b.inst["tcc"]
        for k in ("u10", "v10", "si10", "wdir10"):
            sfc[k] = b.inst[k]
    pl = b.pl if want_pl else None
    return StepResult(valid=valid, sfc=sfc, pl=pl, source_files=files,
                      wind_check_rms=b.inst.get("_wind_check_rms", float("nan")), n_negative=n_neg,
                      tcc_source=b.inst.get("_tcc_source", ""))

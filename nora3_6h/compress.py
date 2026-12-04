"""Lossy precision reduction (BitRound) for float32 arrays.

Keeps `keepbits` mantissa bits and rounds to nearest (ties to even), as in
Kloewer et al. (2021, Nat. Comput. Sci.) and numcodecs.BitRound. The trailing
zero bits make zlib/zstd compression much more effective. The relative error
is at most 2**-(keepbits+1); zeros stay exactly zero, NaN stays NaN.
Implemented with numpy so it does not depend on the netCDF-C version.
"""
from __future__ import annotations

import numpy as np

_MANTISSA_BITS = 23


def bitround(a: np.ndarray, keepbits: int) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float32)
    if keepbits >= _MANTISSA_BITS:
        return a
    if keepbits < 1:
        raise ValueError("keepbits must be >= 1")
    drop = _MANTISSA_BITS - keepbits
    b = a.view(np.uint32).copy()
    half_minus_one = np.uint32((1 << (drop - 1)) - 1)
    lsb = (b >> np.uint32(drop)) & np.uint32(1)
    b += half_minus_one + lsb
    b &= np.uint32((0xFFFFFFFF >> drop) << drop)
    out = b.view(np.float32)
    nan = np.isnan(a)
    if nan.any():
        out[nan] = np.nan
    return out

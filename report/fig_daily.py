"""Figure 5: one day (2023-08-07, storm Hans) in the three daily definitions.
Rows: 0606, 1818, 0000; columns: tp, mx2t, mn2t.
Input: scripts/daily_case.py --start 2023-08-06 --end 2023-08-09 (daily_case.nc)."""
import numpy as np, netCDF4, matplotlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import parse, save  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from pyproj import Transformer

A = parse(__doc__, inputs=("daily_case",), grid=True)
CASE, GRID = A.daily_case, A.grid
DAY = 1                                                       # index of 2023-08-07 in the file

c = netCDF4.Dataset(CASE)
lsm = netCDF4.Dataset(GRID).variables["lsm"][:]
lat = c.variables["latitude"][:].astype(float); lon = c.variables["longitude"][:].astype(float)
PD = "+proj=lcc +lat_0=63 +lon_0=15 +lat_1=63 +lat_2=63 +no_defs +R=6371000"
fwd = Transformer.from_crs("EPSG:4326", PD, always_xy=True)
X, Y = fwd.transform(lon, lat); X = np.asarray(X) / 1e3; Y = np.asarray(Y) / 1e3

# same region as Figure 2a,b
bx = np.r_[np.linspace(1, 24, 50), np.full(50, 24), np.linspace(24, 1, 50), np.full(50, 1)]
by = np.r_[np.full(50, 55.0), np.linspace(55, 65.5, 50), np.full(50, 65.5), np.linspace(65.5, 55, 50)]
rx, ry = fwd.transform(bx, by); rx = np.asarray(rx) / 1e3; ry = np.asarray(ry) / 1e3
xlim = (rx.min(), rx.max()); ylim = (ry.min(), ry.max())
sel = (X > xlim[0] - 100) & (X < xlim[1] + 100) & (Y > ylim[0] - 100) & (Y < ylim[1] + 100)
jj, ii = np.where(sel); S = (slice(jj.min(), jj.max() + 1), slice(ii.min(), ii.max() + 1))

lev_tp = [1, 2, 5, 10, 20, 30, 40, 60, 80, 100]
cmap_tp = ListedColormap(["#d6ecf7", "#a9d4ee", "#74b3e0", "#3f8fcf", "#1f63b5",
                          "#4c3ba6", "#7d2fa1", "#b0278b", "#d8436a", "#ee7a4c"])
cmap_tp.set_under("none"); cmap_tp.set_over("#f6b04a")
norm_tp = BoundaryNorm(lev_tp, cmap_tp.N, extend="max")
lev_t = np.arange(-2, 31, 2)
cmap_t = plt.get_cmap("RdYlBu_r", len(lev_t) + 1)
norm_t = BoundaryNorm(lev_t, cmap_t.N, extend="both")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(5.9, 5.55))
gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 0.045], wspace=0.04, hspace=0.09,
                      left=0.055, right=0.99, top=0.965, bottom=0.08)
defs = ("0606", "1818", "0000")
win = {"0606": "06 Aug 06 – 07 Aug 06 UTC", "1818": "06 Aug 18 – 07 Aug 18 UTC",
       "0000": "07 Aug 00 – 08 Aug 00 UTC"}
cols = (("tp", "total precipitation"), ("mx2t", "maximum temperature"), ("mn2t", "minimum temperature"))
letters = iter("abcdefghi")
pm = {}
for r, d in enumerate(defs):
    for k, (v, title) in enumerate(cols):
        ax = fig.add_subplot(gs[r, k])
        ax.set_facecolor("#eef4f8")
        a = c.variables[f"{v}_{d}"][DAY][S].astype(float)
        if v == "tp":
            ax.contourf(X[S], Y[S], lsm[S], levels=[0.5, 2], colors=["#e7e3d8"])
            pm[v] = ax.pcolormesh(X[S], Y[S], np.ma.masked_less(a, lev_tp[0]), cmap=cmap_tp, norm=norm_tp,
                                  shading="nearest", rasterized=True)
            txt = f"mean {np.mean(a[lsm[S] >= 0.5]):.1f} mm"
        else:
            pm[v] = ax.pcolormesh(X[S], Y[S], a - 273.15, cmap=cmap_t, norm=norm_t, shading="nearest",
                                  rasterized=True)
            txt = f"mean {np.mean(a[lsm[S] >= 0.5]) - 273.15:.1f} °C"
        ax.contour(X[S], Y[S], lsm[S], levels=[0.5], colors="#3d3a35", linewidths=0.3)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.03, 0.97, f"({next(letters)})", transform=ax.transAxes, va="top", fontsize=7.5,
                bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
        ax.text(0.97, 0.03, txt + " (land)", transform=ax.transAxes, ha="right", fontsize=6.2,
                bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
        if r == 0:
            ax.set_title(f"{title} ({v})", fontsize=7.8)
        if k == 0:
            ax.set_ylabel(f"{d}\n{win[d]}", fontsize=7)
cax = fig.add_subplot(gs[3, 0])
cb = fig.colorbar(pm["tp"], cax=cax, orientation="horizontal", ticks=lev_tp[::2] + [100])
cb.set_label("daily precipitation (mm)", fontsize=7); cb.ax.tick_params(labelsize=6.3, length=2)
cax = fig.add_subplot(gs[3, 1:])
cb = fig.colorbar(pm["mx2t"], cax=cax, orientation="horizontal", ticks=lev_t[::2])
cb.set_label("2 m temperature (°C), maximum and minimum of the day", fontsize=7)
cb.ax.tick_params(labelsize=6.3, length=2)
save(fig, A.out, "fig_daily")

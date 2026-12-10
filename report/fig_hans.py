"""Figure 2: storm Hans, 6-hourly archive. (a, b) msl, 10 m wind and 6-h precipitation;
(c) grid bearing of NORA3 (angle between grid +y axis and true north).
Input: hans_fig2.nc from report/extract_hans.py (it contains the grid as well)."""
import numpy as np, netCDF4, matplotlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import parse, save  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from pyproj import Transformer

A = parse(__doc__, inputs=("hans_fig2",))
ds = netCDF4.Dataset(A.hans_fig2)
lat = ds.variables["latitude"][:].astype(float); lon = ds.variables["longitude"][:].astype(float)
times = netCDF4.num2date(ds.variables["time"][:], ds.variables["time"].units)
lsm = ds.variables["lsm"][:]; beta = ds.variables["grid_bearing"][:]

# display projection: Lambert conformal centred on Scandinavia (north up), as MET Nordic
PD = "+proj=lcc +lat_0=63 +lon_0=15 +lat_1=63 +lat_2=63 +no_defs +R=6371000"
fwd = Transformer.from_crs("EPSG:4326", PD, always_xy=True)
X, Y = fwd.transform(lon, lat); X /= 1e3; Y /= 1e3          # km

def unit_vectors(lo, la, d=0.05):
    """east and north unit vectors of the display projection at (lo, la)"""
    x0, y0 = fwd.transform(lo, la)
    xe, ye = fwd.transform(lo + d / np.cos(np.radians(la)), la)
    xn, yn = fwd.transform(lo, la + d)
    e = np.stack([xe - x0, ye - y0]); n = np.stack([xn - x0, yn - y0])
    return e / np.hypot(*e), n / np.hypot(*n)

# region of panels a, b (display km)
bx = np.r_[np.linspace(1, 24, 50), np.full(50, 24), np.linspace(24, 1, 50), np.full(50, 1)]
by = np.r_[np.full(50, 55.0), np.linspace(55, 65.5, 50), np.full(50, 65.5), np.linspace(65.5, 55, 50)]
rx, ry = fwd.transform(bx, by); rx = np.asarray(rx) / 1e3; ry = np.asarray(ry) / 1e3
xlim = (rx.min(), rx.max()); ylim = (ry.min(), ry.max())
sel = (X > xlim[0] - 200) & (X < xlim[1] + 200) & (Y > ylim[0] - 200) & (Y < ylim[1] + 200)
jj, ii = np.where(sel); j0, j1, i0, i1 = jj.min(), jj.max() + 1, ii.min(), ii.max() + 1
S = (slice(j0, j1), slice(i0, i1))

# precipitation colours (6-h totals, mm)
lev_tp = [0.5, 1, 2, 5, 10, 15, 20, 30, 40, 60]
cmap_tp = ListedColormap(["#d6ecf7", "#a9d4ee", "#74b3e0", "#3f8fcf", "#1f63b5",
                          "#4c3ba6", "#7d2fa1", "#b0278b", "#d8436a", "#ee7a4c"])
cmap_tp.set_under("none"); cmap_tp.set_over("#f6b04a")
norm_tp = BoundaryNorm(lev_tp, cmap_tp.N)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(5.9, 2.56))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.83], height_ratios=[1, 0.05], wspace=0.06, hspace=0.10,
                      left=0.01, right=0.99, top=0.915, bottom=0.16)

def base(ax):
    ax.set_facecolor("#eef4f8")
    ax.contourf(X[S], Y[S], lsm[S], levels=[0.5, 2], colors=["#e7e3d8"])
    ax.contour(X[S], Y[S], lsm[S], levels=[0.5], colors="#6b665c", linewidths=0.35)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])

step = 30                                            # one arrow every 90 km
for k, (it, label) in enumerate(((0, "a"), (2, "b"))):
    ax = fig.add_subplot(gs[0, k]); base(ax)
    tp = ds.variables["tp"][it][S]
    pm = ax.pcolormesh(X[S], Y[S], np.ma.masked_less(tp, lev_tp[0]), cmap=cmap_tp, norm=norm_tp,
                       shading="nearest", rasterized=True)
    ax.contour(X[S], Y[S], lsm[S], levels=[0.5], colors="#6b665c", linewidths=0.35)
    msl = ds.variables["msl"][it][S] / 100.0
    cs = ax.contour(X[S], Y[S], msl, levels=np.arange(960, 1040, 4), colors="k", linewidths=0.55)
    ax.clabel(cs, cs.levels[::2], fontsize=5.5, fmt="%d", inline_spacing=1)
    u = ds.variables["u10"][it][S][::step, ::step]; v = ds.variables["v10"][it][S][::step, ::step]
    lo = lon[S][::step, ::step]; la = lat[S][::step, ::step]
    e, n = unit_vectors(lo, la)
    ud = u * e[0] + v * n[0]; vd = u * e[1] + v * n[1]
    xq = X[S][::step, ::step]; yq = Y[S][::step, ::step]
    inside = (xq > xlim[0]) & (xq < xlim[1]) & (yq > ylim[0]) & (yq < ylim[1])
    q = ax.quiver(xq[inside], yq[inside], ud[inside], vd[inside], scale=200, width=0.0055,
                  headwidth=3.4, headlength=3.8, color="#1b1b1b", zorder=5)
    t = times[it]
    ax.set_title(f"({label}) {t.year}-{t.month:02d}-{t.day:02d} {t.hour:02d} UTC", fontsize=8, loc="left")
    if k == 0:
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((0.56, 0.012), 0.425, 0.105, transform=ax.transAxes, facecolor="white",
                               edgecolor="#888888", lw=0.4, zorder=6))
        ax.quiverkey(q, 0.89, 0.062, 10, "10 m s$^{-1}$", labelpos="W", fontproperties={"size": 6.3},
                     coordinates="axes", zorder=7)
cax = fig.add_subplot(gs[1, 0:2])
cb = fig.colorbar(pm, cax=cax, orientation="horizontal", extend="max", ticks=lev_tp)
cb.set_ticklabels(["0.5"] + [f"{v:g}" for v in lev_tp[1:]])
cb.set_label("6-h precipitation ending at the valid time (mm); isobars 4 hPa; arrows: 10 m wind",
             fontsize=7)
cb.ax.tick_params(labelsize=6.5, length=2)

# (c) grid bearing over the whole archive domain
ax = fig.add_subplot(gs[0, 2])
ax.set_facecolor("white")
sub = (slice(None, None, 3), slice(None, None, 3))
pb = ax.pcolormesh(X[sub], Y[sub], beta[sub], cmap="YlGnBu", vmin=10, vmax=90, shading="gouraud",
                   rasterized=True)
ax.contour(X[sub], Y[sub], lsm[sub], levels=[0.5], colors="#3d3a35", linewidths=0.35)
cb2 = ax.contour(X[sub], Y[sub], beta[sub], levels=np.arange(20, 90, 10), colors="k", linewidths=0.4)
ax.clabel(cb2, fontsize=5.5, fmt="%d°", inline_spacing=1)
# outline of the archive domain and of panels a, b
ny, nx = lat.shape
edge = np.r_[[(0, i) for i in range(nx)], [(j, nx - 1) for j in range(ny)],
             [(ny - 1, i) for i in range(nx - 1, -1, -1)], [(j, 0) for j in range(ny - 1, -1, -1)]]
ax.plot(X[edge[:, 0], edge[:, 1]], Y[edge[:, 0], edge[:, 1]], color="#1f9ab0", lw=1.0)
ax.plot(np.r_[rx, rx[0]], np.r_[ry, ry[0]], color="#c0392b", lw=0.8, ls="--")
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("(c) grid bearing $\\beta$ of NORA3", fontsize=8, loc="left")
cax2 = fig.add_subplot(gs[1, 2])
c2 = fig.colorbar(pb, cax=cax2, orientation="horizontal", ticks=[10, 30, 50, 70, 90])
c2.set_label("angle grid $+y$ axis / true north (°)", fontsize=7); c2.ax.tick_params(labelsize=6.5, length=2)

save(fig, A.out, "fig_hans")

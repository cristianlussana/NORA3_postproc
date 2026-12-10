"""Figure 3: total cloud cover derived from low/medium/high vs. the real NORA3 total cloud cover.
Input: fig3_tcc.nc from report/extract_tcc.py."""
import numpy as np, netCDF4, matplotlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import parse, save  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from pyproj import Transformer

A = parse(__doc__, inputs=("fig3_tcc",), grid=True)
T = netCDF4.Dataset(A.fig3_tcc)
G = netCDF4.Dataset(A.grid)
lat = G.variables["latitude"][:].astype(float); lon = G.variables["longitude"][:].astype(float)
lsm = G.variables["lsm"][:]
PD = "+proj=lcc +lat_0=63 +lon_0=15 +lat_1=63 +lat_2=63 +no_defs +R=6371000"
X, Y = Transformer.from_crs("EPSG:4326", PD, always_xy=True).transform(lon, lat)
X = np.asarray(X) / 1e3; Y = np.asarray(Y) / 1e3
runs = T.runs.split(); cases = T.cases.split()

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.2, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(5.9, 5.45))
gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.0], hspace=0.52, left=0.08, right=0.99, top=0.955, bottom=0.065)
top = gs[0].subgridspec(1, 2, width_ratios=[0.80, 1.20], wspace=0.55)
bot = gs[1].subgridspec(2, 3, height_ratios=[1, 0.055], wspace=0.04, hspace=0.12)

# (a) 2-D histogram, random overlap
ax = fig.add_subplot(top[0])
e = T.variables["edges"][:]; h = T.variables["hist_random"][:]
pm = ax.pcolormesh(e, e, np.ma.masked_equal(h.T, 0), norm=LogNorm(vmin=10, vmax=h.max()), cmap="magma_r",
                   rasterized=True)
ax.plot([0, 1], [0, 1], color="#1f9ab0", lw=0.8)
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
ax.set_xlabel("real total cloud cover"); ax.set_ylabel("derived, $1-(1-L)(1-M)(1-H)$")
ax.set_title("(a) all 24 runs, 23.1 million points", loc="left", fontsize=7.6)
cb = fig.colorbar(pm, ax=ax, fraction=0.046, pad=0.025); cb.set_label("grid points", fontsize=6.3)
cb.ax.tick_params(labelsize=6)
ax.text(0.04, 0.95, "bias $-$0.005\nRMSE 0.055\ncorr. 0.989", transform=ax.transAxes, va="top", fontsize=6.5,
        bbox=dict(facecolor="white", edgecolor="#999999", lw=0.4, pad=2))

# (b) RMSE per run, both overlap assumptions
ax = fig.add_subplot(top[1])
r_rand = T.variables["rmse_random"][:]; r_max = T.variables["rmse_max"][:]
k = np.arange(len(runs))
ax.bar(k - 0.2, r_rand, 0.4, color="#1f9ab0", label="random overlap")
ax.bar(k + 0.2, r_max, 0.4, color="#c9c4b5", label="maximum overlap")
ax.set_xticks(k)
ax.set_xticklabels([f"{r[:7]} {r[11:13]}" for r in runs], rotation=90, fontsize=5.6)
ax.set_ylabel("RMSE")
ax.set_xlim(-0.7, len(runs) - 0.3)
for b in (7.5, 15.5):
    ax.axvline(b, color="#999999", lw=0.4)
for c in cases:
    i = runs.index(c); ax.annotate("map", (i, max(r_rand[i], r_max[i])), xytext=(0, 3), textcoords="offset points",
                                   ha="center", fontsize=5.6, color="#c0392b")
ax.legend(fontsize=6.2, frameon=False, loc="upper right")
ax.set_title("(b) RMSE of each run (day, UTC)", loc="left", fontsize=7.6)
ax.spines[["top", "right"]].set_visible(False)

# (c-e) maps
sub = (slice(None, None, 2), slice(None, None, 2))
ny, nx = lat.shape
edge = np.r_[[(0, i) for i in range(nx)], [(j, nx - 1) for j in range(ny)],
             [(ny - 1, i) for i in range(nx - 1, -1, -1)], [(j, 0) for j in range(ny - 1, -1, -1)]]
def base(ax, coast="#3d3a35"):
    ax.plot(X[edge[:, 0], edge[:, 1]], Y[edge[:, 0], edge[:, 1]], color="#1f9ab0", lw=0.6)
    ax.contour(X[sub], Y[sub], lsm[sub], levels=[0.5], colors=coast, linewidths=0.3)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)

real = T.variables["tcc_real"][:]; der = T.variables["tcc_derived"][:]
ax = fig.add_subplot(bot[0, 0])
p1 = ax.pcolormesh(X[sub], Y[sub], real[0][sub], cmap="Greys", vmin=0, vmax=1.35, shading="nearest", rasterized=True)
base(ax, coast="#f2c14e"); ax.set_title(f"(c) real tcc\n{cases[0][:10]} {cases[0][11:13]} UTC", loc="left", fontsize=7.2)
norm = TwoSlopeNorm(vmin=-0.8, vcenter=0, vmax=0.8)
for j, (i, lab) in enumerate(((0, "d"), (1, "e"))):
    ax = fig.add_subplot(bot[0, j + 1])
    p2 = ax.pcolormesh(X[sub], Y[sub], (der[i] - real[i])[sub], cmap="RdBu_r", norm=norm, shading="nearest",
                       rasterized=True)
    base(ax)
    rm = r_rand[runs.index(cases[i])]
    ax.set_title(f"({lab}) derived $-$ real\n{cases[i][:10]} {cases[i][11:13]} UTC", loc="left", fontsize=7.2)
    ax.text(0.03, 0.04, f"RMSE {rm:.3f}", transform=ax.transAxes, fontsize=6.3,
            bbox=dict(facecolor="white", edgecolor="#999999", lw=0.4, pad=1.5))
c1 = fig.colorbar(p1, cax=fig.add_subplot(bot[1, 0]), orientation="horizontal", ticks=[0, 0.5, 1]); c1.ax.set_xlim(0, 1)
c1.set_label("total cloud cover (white: clear)", fontsize=6.5); c1.ax.tick_params(labelsize=6, length=2)
c2 = fig.colorbar(p2, cax=fig.add_subplot(bot[1, 1:]), orientation="horizontal", extend="both",
                  ticks=[-0.8, -0.4, 0, 0.4, 0.8])
c2.set_label("derived $-$ real total cloud cover", fontsize=6.5); c2.ax.tick_params(labelsize=6, length=2)

save(fig, A.out, "fig_tcc", preview_dpi=150)

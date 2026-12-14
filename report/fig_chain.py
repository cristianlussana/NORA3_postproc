"""Figure 1: processing chain (vector PDF, 640 x 436 pt). No input data.
Extra package: cairocffi."""
import math
import sys
from pathlib import Path

import cairocffi as cairo

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import parse  # noqa: E402

A = parse(__doc__)
W, H = 640, 436                                   # points; scaled to \textwidth in LaTeX
OUTFILE = Path(A.out) / "fig_chain.pdf"
surf = cairo.PDFSurface(str(OUTFILE), W, H)
c = cairo.Context(surf)
FONT = "DejaVu Sans"
BLUE = (0.10, 0.62, 0.70); DARK = (0.15, 0.17, 0.20); GREY = (0.45, 0.47, 0.50)
ORANGE = (0.82, 0.40, 0.12)
FILL_IN = (0.93, 0.92, 0.89); FILL_STEP = (0.94, 0.97, 0.98); FILL_OUT = (0.86, 0.94, 0.96)
FILL_CHK = (0.99, 0.95, 0.91)


def rbox(x, y, w, h, fill, stroke, lw=1.0, dash=None, r=6):
    c.new_path()
    c.arc(x + w - r, y + r, r, -1.5708, 0); c.arc(x + w - r, y + h - r, r, 0, 1.5708)
    c.arc(x + r, y + h - r, r, 1.5708, 3.1416); c.arc(x + r, y + r, r, 3.1416, 4.7124); c.close_path()
    c.set_source_rgb(*fill); c.fill_preserve()
    c.set_source_rgb(*stroke); c.set_line_width(lw); c.set_dash(dash or [])
    c.stroke(); c.set_dash([])


def text(x, y, s, size=8.0, bold=False, rgb=DARK, italic=False, anchor="left"):
    c.select_font_face(FONT, cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL,
                       cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    c.set_font_size(size)
    if anchor == "center":
        x -= c.text_extents(s)[4] / 2
    c.move_to(x, y); c.set_source_rgb(*rgb); c.show_text(s)


def box(x, y, w, title, lines, fill=FILL_STEP, stroke=GREY, lw=0.9, dash=None, tcol=DARK, size=7.4):
    h = 15 + 10.2 * len(lines) + 3
    rbox(x, y, w, h, fill, stroke, lw, dash)
    text(x + 7, y + 12, title, 8.2, True, tcol)
    for i, s in enumerate(lines):
        text(x + 7, y + 24 + 10.2 * i, s, size)
    return y + h


def arrow(x0, y0, x1, y1, rgb=GREY, lw=1.1, dash=None):
    c.set_source_rgb(*rgb); c.set_line_width(lw); c.set_dash(dash or [])
    c.move_to(x0, y0); c.line_to(x1, y1); c.stroke(); c.set_dash([])
    a = math.atan2(y1 - y0, x1 - x0); L = 6.5
    c.move_to(x1, y1)
    c.line_to(x1 - L * math.cos(a - 0.4), y1 - L * math.sin(a - 0.4))
    c.line_to(x1 - L * math.cos(a + 0.4), y1 - L * math.sin(a + 0.4)); c.close_path(); c.fill()


def elbow(points, rgb=GREY, lw=1.1, dash=None):
    c.set_source_rgb(*rgb); c.set_line_width(lw); c.set_dash(dash or [])
    c.move_to(*points[0])
    for p in points[1:-1]:
        c.line_to(*p)
    c.stroke(); c.set_dash([])
    arrow(*points[-2], *points[-1], rgb, lw, dash)


# ------------------------------------------------------------------ column headers
X1, W1 = 8, 150; X2, W2 = 182, 218; X3, W3 = 428, 204
for x, w, t in ((X1, W1, "Input"), (X2, W2, "6-hourly stage  (make_6h.py)"),
                (X3, W3, "Daily stage  (make_daily.py)")):
    text(x + w / 2, 16, t, 9.5, True, DARK, anchor="center")
    c.set_source_rgb(*GREY); c.set_line_width(0.6); c.move_to(x, 22); c.line_to(x + w, 22); c.stroke()

# ------------------------------------------------------------------ 6-hourly stage
y = 34; gap = 9
steps = [
    ("1  Domain crop", ["MET Nordic + 200 km → 1086 × 886", "points (domain.json)"]),
    ("2  Read 8 files per step T", ["run T−12 h: leads +6 … +9", "run T−6 h:   leads +3 … +6"]),
    ("3  Values over (T−6 h, T]", ["de-accumulate sums, mean, max, min;", "instantaneous values at T"]),
    ("4  Wind rotation", ["grid x/y → east/north (ERA5 convention),", "checked at every step"]),
    ("5  Total cloud cover", ["from low/medium/high cloud cover", "where missing (2010-08 … 2012-01)"]),
    ("6  Precision and compression", ["BitRound (12–16 kept bits), zlib"]),
]
ends = []
for i, (t, ls) in enumerate(steps):
    e = box(X2, y, W2, t, ls)
    ends.append((y, e))
    if i > 0:
        arrow(X2 + W2 / 2, ends[i - 1][1], X2 + W2 / 2, y)
    y = e + gap
y6 = y + 2
e6 = box(X2, y6, W2, "6-hourly archive", ["sfc: 20 variables;  pl: 6 variables × 4 levels",
                                          "invariant: lat/lon, z, lsm, grid bearing",
                                          "96 180 steps, 1961-01-01 … 2026-11-01, 4.6 TB"],
         FILL_OUT, BLUE, 2.2, tcol=BLUE)
arrow(X2 + W2 / 2, ends[-1][1], X2 + W2 / 2, y6)

# inputs, aligned with the steps they feed
box(X1, ends[0][0], W1, "MET Nordic grid", ["1 km, 1796 × 2321 points", "thredds.met.no (OPeNDAP)"], FILL_IN)
arrow(X1 + W1, ends[0][0] + 22, X2, ends[0][0] + 22)
box(X1, ends[1][0], W1, "NORA3 fp files", ["HARMONIE-AROME 3 km, 1961–2026", "4 runs per day (00, 06, 12, 18)",
                                          "lead times +3 … +9 h", "889 × 1489 points, Lustre"], FILL_IN)
arrow(X1 + W1, ends[1][0] + 22, X2, ends[1][0] + 22)
box(X1, y6, W1, "NORA3 sfx file", ["SST undefined over land", "→ land-sea mask (lsm)"], FILL_IN)
arrow(X1 + W1, y6 + 22, X2, y6 + 22)

# checks of the 6-hourly stage
yc = e6 + 14
ec = box(X2, yc, W2, "Checks", ["check_source: variables, accumulation, signs",
                                "check_archive: files, structure, values",
                                "fix_tcwv_units: units of tcwv (kg m⁻²)"],
         FILL_CHK, ORANGE, 1.0, [4, 2.5], tcol=ORANGE)
arrow(X2 + W2 / 2, e6, X2 + W2 / 2, yc, ORANGE, 1.0, [3, 2])

# ------------------------------------------------------------------ daily stage
d1 = box(X3, 34, W3, "7  Day definitions (day D)", ["0606: (D−1 06, D 06]  end date",
                                                    "1818: (D−1 18, D 18]  end date",
                                                    "0000: (D 00, D+1 00]  calendar day"])
d2 = box(X3, d1 + gap, W3, "8  Aggregation of 5 stamps s₀ … s₄", ["sums, mean, max/min: s₁ … s₄",
                                                                  "instantaneous: trapezoidal rule",
                                                                  "(s₀/2 + s₁ + s₂ + s₃ + s₄/2) / 4",
                                                                  "wdir10 from daily mean u10, v10"])
arrow(X3 + W3 / 2, d1, X3 + W3 / 2, d1 + gap)
y9 = d2 + gap + 2
d3 = box(X3, y9, W3, "Daily datasets", ["3 definitions × {sfc, pl} × 790 months",
                                        "monthly netCDF, time = D 00 UTC,",
                                        "time_bnds = window; 4740 files, 3.4 TB"],
         FILL_OUT, BLUE, 2.2, tcol=BLUE)
arrow(X3 + W3 / 2, d2, X3 + W3 / 2, y9)
d4 = box(X3, d3 + 14, W3, "Zarr datasets (anemoi)", ["one store per definition and decade",
                                                       "52 variables, Zarr v3, ~4 TB",
                                                       "same statistics (1961–2025)"],
         FILL_OUT, BLUE, 2.2, tcol=BLUE)
arrow(X3 + W3 / 2, d3, X3 + W3 / 2, d3 + 14)

# 6-hourly archive -> daily stage
mid = X2 + W2 + 14
elbow([(X2 + W2, y6 + 22), (mid, y6 + 22), (mid, 34 + 22), (X3, 34 + 22)], BLUE, 1.4)

surf.finish()
print(f"written {OUTFILE}")

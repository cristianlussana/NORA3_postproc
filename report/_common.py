"""Shared command line for the report figure scripts."""
import argparse
import os
from pathlib import Path

INVARIANT = "/lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly/nora3_invariant.nc"


def parse(doc, inputs=(), grid=False):
    """inputs: names of positional input files; grid: add --grid (invariant file: lat, lon, lsm)."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in inputs:
        p.add_argument(name)
    if grid:
        p.add_argument("--grid", default=os.environ.get("NORA3_INVARIANT", INVARIANT),
                       help="file with latitude, longitude, lsm on the archive grid (default: invariant file)")
    p.add_argument("--out", default=".", help="output folder")
    a = p.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    return a


def save(fig, out, name, dpi=300, preview_dpi=130):
    """<out>/<name>.pdf for the report and <out>/<name>_preview.png."""
    fig.savefig(Path(out) / f"{name}.pdf", dpi=dpi)
    fig.savefig(Path(out) / f"{name}_preview.png", dpi=preview_dpi)
    print(f"written {Path(out) / name}.pdf")

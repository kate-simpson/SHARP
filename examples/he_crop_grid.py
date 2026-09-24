#!/usr/bin/env python
"""Render the H&E with a coordinate grid for choosing `he_crop`.

`he_crop` coordinates must be in the SAME frame the registration runs in: the
oriented, work-resolution hematoxylin -- NOT full-resolution NDPI pixels. This
tool loads exactly that frame (same load_he call the pipeline uses) and draws it
with labelled row/column tick marks, plus a faint grid, so you can read the crop
box `row0,row1,col0,col1` directly off the axes.

The box you put in the manifest `he_crop` column keeps the tissue and removes
the background-stain region:  he_crop = "row0,row1,col0,col1"

Usage:
    python he_crop_grid.py <he_ndpi_path> [--rot90 1] [--fliplr/--no-fliplr]
        --he-full-mpp MPP [--downsample 4] [--work-mpp 1.0] [--out grid.png]

Example:
    python he_crop_grid.py data/he.ndpi --he-full-mpp <MPP> --out he_grid.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("he", type=Path, help="path to the H&E .ndpi (or pyramid)")
    ap.add_argument("--rot90", type=int, default=1, help="rot90_k (pipeline default 1)")
    ap.add_argument("--fliplr", action="store_true", default=True,
                    help="left-right flip (pipeline default True)")
    ap.add_argument("--no-fliplr", dest="fliplr", action="store_false")
    ap.add_argument("--he-full-mpp", type=float, required=True,
                    help="full-resolution H&E pixel size in um/px (no default)")
    ap.add_argument("--downsample", type=int, default=4,
                    help="he_pyramid_downsample (pipeline default 4)")
    ap.add_argument("--work-mpp", type=float, default=1.0)
    ap.add_argument("--ticks", type=int, default=20,
                    help="approx number of grid lines per axis (default 20)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output PNG (default: <he_dir>/he_crop_grid.png)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    from sharp.io_images import load_he

    print(f"Loading H&E in the registration frame "
          f"(rot90={args.rot90}, fliplr={args.fliplr}, work_mpp={args.work_mpp})...")
    he = load_he(
        args.he, args.he_full_mpp, args.downsample, args.work_mpp,
        rot90_k=args.rot90, fliplr=args.fliplr,
    )
    rgb = he.rgb_oriented
    h, w = rgb.shape[:2]
    print(f"Oriented hematoxylin frame: width(cols)={w}, height(rows)={h}")
    print(f"  -> he_crop is 'row0,row1,col0,col1' with rows in 0..{h}, cols in 0..{w}")

    # tick spacing rounded to a nice number
    raw = max(w, h) / max(args.ticks, 1)
    nice = max(int(round(raw / 500.0)) * 500, 500)

    fig, ax = plt.subplots(figsize=(16, 16 * h / max(w, 1)))
    ax.imshow(rgb)
    ax.xaxis.set_major_locator(MultipleLocator(nice))
    ax.yaxis.set_major_locator(MultipleLocator(nice))
    ax.grid(True, which="major", color="#39FF14", linewidth=0.5, alpha=0.6)
    ax.set_xlabel("col  (x)   <- he_crop col0..col1 ->")
    ax.set_ylabel("row  (y)   <- he_crop row0..row1 ->")
    ax.set_title(
        f"H&E in registration frame  (rot90={args.rot90}, fliplr={args.fliplr})\n"
        f"frame size: rows 0..{h}, cols 0..{w}   |   grid every {nice}px\n"
        f"he_crop = 'row0,row1,col0,col1'"
    )
    ax.tick_params(labelsize=8)
    for lab in ax.get_xticklabels():
        lab.set_rotation(90)

    out = args.out or (args.he.parent / "he_crop_grid.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nWrote {out}")
    print("Read the box off the green grid: the row/col where tissue starts and")
    print("ends, EXCLUDING the background-stain region you want gone.")
    print("Then set manifest  he_crop = 'row0,row1,col0,col1'  for this slide.")


if __name__ == "__main__":
    main()

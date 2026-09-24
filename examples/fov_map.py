#!/usr/bin/env python
"""Render a numbered FOV map over the stitched CosMx DNA.

Each pixel of the stitched labels image Szudzik-encodes its (fov, cell); this
decodes every pixel to its FOV, then draws the DNA with FOV regions tinted and
labelled with their FOV number at each region's centroid. Open the resulting
PNG next to the H&E overlay (qc_overlay_syn.png or qc_orientation.png) to read
off which FOVs have CosMx tissue but NO matching H&E -- those are the numbers to
put in the manifest `drop_fovs` column.

The image is drawn in the SAME orientation the pipeline registers in (rot90_k +
fliplr), so positions match the overlays directly.

Usage:
    python fov_map.py <stitched_zarr_dir> [--rot90 1] [--fliplr] [--out fov_map.png]

`stitched_zarr_dir` is the slide's stitched folder (the one with images/DNA and
images/labels), e.g.
  registration_out/SAMPLE_A/stitched
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _orient(arr: np.ndarray, rot90_k: int, fliplr: bool) -> np.ndarray:
    out = np.rot90(arr, k=rot90_k)
    if fliplr:
        out = np.fliplr(out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stitched", type=Path,
                    help="slide stitched folder (has images/DNA, images/labels)")
    ap.add_argument("--rot90", type=int, default=1,
                    help="rot90_k used in the pipeline (default 1)")
    ap.add_argument("--fliplr", action="store_true", default=True,
                    help="apply left-right flip (pipeline default True)")
    ap.add_argument("--no-fliplr", dest="fliplr", action="store_false")
    ap.add_argument("--level", type=int, default=None,
                    help="pyramid level to read (default: a coarse one ~level 3)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output PNG (default: <stitched>/../fov_map.png)")
    args = ap.parse_args()

    import zarr
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import ndimage

    from sharp.pairing import unpair_szudzik
    from sharp.stitch import stitched_subpaths

    dna_zarr, labels_zarr = stitched_subpaths(args.stitched)

    z_lbl = zarr.open(str(labels_zarr), mode="r")
    z_dna = zarr.open(str(dna_zarr), mode="r")
    # choose a coarse level so this is fast and legible
    levels = sorted(int(k) for k in z_lbl.keys() if str(k).isdigit())
    level = args.level if args.level is not None else (levels[min(3, len(levels) - 1)])
    print(f"Reading level {level} of {levels}")

    labels = np.squeeze(z_lbl[str(level)][:]).astype(np.uint32)
    dna = np.squeeze(z_dna[str(level)][:]).astype(np.float32)
    if dna.shape != labels.shape:
        # resize dna to labels frame if levels differ in squeeze
        from skimage.transform import resize
        dna = resize(dna, labels.shape, order=1, preserve_range=True).astype(np.float32)

    # decode every nonzero pixel to its FOV
    fov_img = np.zeros(labels.shape, dtype=np.int32)
    nz = labels > 0
    if nz.any():
        fov_of = unpair_szudzik(labels[nz])[0]
        fov_img[nz] = fov_of.astype(np.int32)

    # orient to match the pipeline / overlays
    dna_o = _orient(dna, args.rot90, args.fliplr)
    fov_o = _orient(fov_img, args.rot90, args.fliplr)

    fovs = sorted(int(f) for f in np.unique(fov_o) if f > 0)
    print(f"{len(fovs)} FOVs present: {fovs}")

    # normalize DNA for display
    p1, p99 = np.percentile(dna_o[dna_o > 0], [1, 99]) if (dna_o > 0).any() else (0, 1)
    disp = np.clip((dna_o - p1) / max(p99 - p1, 1e-6), 0, 1)

    fig, ax = plt.subplots(figsize=(14, 14 * dna_o.shape[0] / max(dna_o.shape[1], 1)))
    ax.imshow(disp, cmap="gray")
    # tint FOV regions faintly and number them at their centroids
    rng = np.random.default_rng(0)
    for f in fovs:
        m = fov_o == f
        if not m.any():
            continue
        cy, cx = ndimage.center_of_mass(m)
        ax.contour(m, levels=[0.5], colors=["#39FF14"], linewidths=0.6, alpha=0.7)
        ax.text(cx, cy, str(f), color="#39FF14", fontsize=8, ha="center",
                va="center", weight="bold",
                bbox=dict(boxstyle="round,pad=0.1", fc="black", ec="none", alpha=0.5))
    ax.set_title(f"CosMx FOV map (oriented rot90={args.rot90}, fliplr={args.fliplr})  "
                 f"- {len(fovs)} FOVs")
    ax.axis("off")

    out = args.out or (args.stitched.parent / "fov_map.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    print("\nOpen this next to qc_overlay_syn.png (or qc_orientation.png).")
    print("FOVs that have DNA here but NO H&E tissue in the overlay are the")
    print("numbers to put in the manifest `drop_fovs` column for this slide.")


if __name__ == "__main__":
    main()

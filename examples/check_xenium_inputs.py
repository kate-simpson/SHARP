"""Pre-flight check for a Xenium + H&E run. Reads nothing heavy, changes nothing.

Run this BEFORE run_pipeline. It answers the questions that otherwise only
surface twenty minutes into a failed run: is the morphology image where the
package expects, what pixel size will it use, do the boundary columns parse,
how many cells are there, and how big will the working canvas be.

    python check_xenium_inputs.py "D:\\path\\to\\xenium_output" "D:\\path\\to\\he.ome.tif"
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from sharp.xenium import (
    read_boundaries,
    read_experiment,
    resolve_boundaries_path,
    resolve_morphology_path,
    resolve_pixel_size,
)

WORK_MPP = 1.0          # must match RegistrationConfig(pixels.work_mpp)
# The H&E pixel size has no default in sharp. Set this to the value you will
# configure as pixels.he_full_mpp, or leave None to check what the file declares.
HE_FULL_MPP = None


def ok(msg):
    print(f"  [ok]   {msg}")


def warn(msg):
    print(f"  [WARN] {msg}")


def main(xenium_dir: str, he_path: str | None = None) -> int:
    xdir = Path(xenium_dir)
    problems = 0

    print(f"\n=== Xenium folder: {xdir} ===")
    if not xdir.exists():
        print(f"  [FAIL] folder does not exist")
        return 1
    names = sorted(p.name for p in xdir.iterdir())
    print(f"  contents ({len(names)} entries): {', '.join(names[:12])}"
          + (" ..." if len(names) > 12 else ""))

    # --- run metadata + pixel size ---
    print("\n=== Pixel size ===")
    exp = read_experiment(xdir)
    if exp:
        ok(f"experiment.xenium found (run: {exp.get('run_name', '?')})")
    else:
        warn("no experiment.xenium -- pixel size will fall back to OME-XML or 0.2125")
    mpp = resolve_pixel_size(xdir)
    print(f"  resolved Xenium mpp = {mpp}")
    if mpp not in (0.2125, 0.2138):
        warn(f"{mpp} is not a standard Xenium pixel size (0.2125 / 0.2138). "
             "Confirm this is right -- everything downstream scales by it.")

    # --- morphology image ---
    print("\n=== Morphology (DAPI) image ===")
    try:
        morph = resolve_morphology_path(xdir)
        ok(f"found {morph.name}")
        with tifffile.TiffFile(morph) as tif:
            series = tif.series[0]
            lv = len(series.levels)
            shape = series.levels[0].shape
        print(f"  full-res shape {shape}, {lv} pyramid level(s)")
        if lv == 1:
            warn("single-level TIFF: the full-resolution image will be loaded and "
                 "downsampled in memory. Workable but slower and RAM-hungry.")
        h_um = shape[-2] * mpp
        w_um = shape[-1] * mpp
        print(f"  physical extent ~{h_um / 1000:.1f} x {w_um / 1000:.1f} mm")
        canvas = (int(h_um / WORK_MPP), int(w_um / WORK_MPP))
        gb = canvas[0] * canvas[1] * 4 / 1e9
        print(f"  working canvas at {WORK_MPP} um/px: {canvas[0]} x {canvas[1]} "
              f"(~{gb:.2f} GB per float32/uint32 array)")
        if gb > 2:
            warn(f"large canvas -- expect >{gb * 5:.0f} GB peak RAM. "
                 "Raise work_mpp to 2.0 if you hit memory limits.")
    except Exception as e:
        print(f"  [FAIL] {e}")
        problems += 1

    # --- boundaries ---
    print("\n=== Boundaries ===")
    for which in ("nucleus", "cell"):
        try:
            bp = resolve_boundaries_path(xdir, which)
            ok(f"{which}: {bp.name}")
            bdf = read_boundaries(bp)
            n_cells = bdf["cell_id"].nunique()
            vpc = len(bdf) / max(n_cells, 1)
            print(f"    {n_cells:,} cells, {len(bdf):,} vertices "
                  f"({vpc:.1f} per cell)")
            print(f"    x range {bdf['vertex_x'].min():.1f}-{bdf['vertex_x'].max():.1f} um, "
                  f"y range {bdf['vertex_y'].min():.1f}-{bdf['vertex_y'].max():.1f} um")
            # sanity: do polygon extents match the image extents?
            try:
                if bdf["vertex_x"].max() > w_um * 1.05 or bdf["vertex_y"].max() > h_um * 1.05:
                    warn("polygon extent exceeds the morphology image extent -- "
                         "the vertices may not be in microns, or the pixel size is wrong.")
                else:
                    ok(f"{which} polygon extent is consistent with the image")
            except NameError:
                pass
            print(f"    example cell_id: {bdf['cell_id'].iloc[0]!r}")
        except Exception as e:
            warn(f"{which}: {e}")

    # --- cells metadata ---
    print("\n=== Cell metadata (optional) ===")
    found = False
    for name in ("cells.csv.gz", "cells.parquet", "cells.csv"):
        p = xdir / name
        if p.exists():
            meta = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
            ok(f"{name}: {len(meta):,} rows")
            print(f"    columns: {', '.join(list(meta.columns)[:10])}"
                  + (" ..." if len(meta.columns) > 10 else ""))
            if "predicted_celltype" not in meta.columns:
                print("    (no cell-type column -- join your own annotation table "
                      "later if you want cell types in the output)")
            found = True
            break
    if not found:
        warn("no cells.csv.gz -- matching still works, just without metadata")

    # --- H&E ---
    if he_path:
        print(f"\n=== H&E: {he_path} ===")
        hp = Path(he_path)
        if not hp.exists():
            print("  [FAIL] file does not exist")
            problems += 1
        else:
            with tifffile.TiffFile(hp) as tif:
                series = tif.series[0]
                lv = len(series.levels)
                shapes = [series.levels[i].shape for i in range(lv)]
                ome = tif.ome_metadata
                tags = tif.pages[0].tags
            shape = shapes[0]
            ok(f"{lv} pyramid level(s), full-res shape {shape}")

            # --- read the DECLARED pixel size rather than trusting the constant
            declared = None
            if ome:
                import re
                m = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', ome)
                if m:
                    declared = float(m.group(1))
                    unit = re.search(r'PhysicalSizeXUnit="([^"]+)"', ome)
                    ok(f"OME-XML declares PhysicalSizeX = {declared} "
                       f"{unit.group(1) if unit else 'um'}")
            if declared is None:
                try:  # fall back to TIFF resolution tags
                    xres = tags["XResolution"].value
                    runit = tags.get("ResolutionUnit")
                    val = xres[0] / xres[1]
                    if runit is not None and int(runit.value) == 3:   # centimetre
                        declared = 1e4 / val
                        ok(f"TIFF XResolution implies {declared:.4f} um/px")
                    elif runit is not None and int(runit.value) == 2:  # inch
                        declared = 25400.0 / val
                        ok(f"TIFF XResolution implies {declared:.4f} um/px")
                except Exception:
                    pass
            if declared is None and HE_FULL_MPP is None:
                warn("no pixel size declared in the file and HE_FULL_MPP is "
                     "unset. sharp has no default: take the value from the "
                     "scanner's record and set pixels.he_full_mpp to it.")
            elif declared is None:
                warn("no pixel size declared in the file -- using the configured "
                     f"HE_FULL_MPP={HE_FULL_MPP}; confirm it against the scanner")
            elif HE_FULL_MPP is not None and abs(declared - HE_FULL_MPP) / HE_FULL_MPP > 0.02:
                warn(f"file says {declared:.4f} um/px but the script/config uses "
                     f"HE_FULL_MPP={HE_FULL_MPP} -- a {100*abs(declared-HE_FULL_MPP)/HE_FULL_MPP:.0f}% "
                     "disagreement. Set pixels.he_full_mpp to the correct value.")
            he_mpp = declared if declared is not None else HE_FULL_MPP
            if he_mpp is None:
                he_mpp = float("nan")   # unknown: level sizes below print as nan

            # --- derive the pyramid downsample from actual level shapes
            if lv > 1:
                factors = [shapes[0][0] / shapes[i][0] for i in range(1, lv)]
                ratios = [factors[0]] + [
                    factors[i] / factors[i - 1] for i in range(1, len(factors))
                ]
                print(f"  level downsample factors (measured): "
                      + ", ".join(f"{r:.2f}" for r in ratios))
                ds = int(round(ratios[0]))
                if ds != 4:
                    warn(f"pyramid steps by {ds}x, not 4x -- set "
                         f"pixels.he_pyramid_downsample={ds}")
            else:
                ds = 4

            eff = [he_mpp * (ds ** i) for i in range(lv)]
            print(f"  level mpp (he_full_mpp={he_mpp:.4f}, downsample={ds}): "
                  + ", ".join(f"{e:.3f}" for e in eff))
            pick = int(np.argmin([abs(e - WORK_MPP) for e in eff]))
            print(f"  level {pick} ({eff[pick]:.3f} um/px) will be used for work_mpp={WORK_MPP}")
            if abs(eff[pick] - WORK_MPP) > 0.5 * WORK_MPP:
                warn("no pyramid level is close to work_mpp; resampling will be "
                     "large. Check he_pyramid_downsample.")
            HE_MPP_USED = he_mpp
            try:
                he_h = shape[0] * HE_MPP_USED / 1000
                he_w = shape[1] * HE_MPP_USED / 1000
                print(f"  physical extent ~{he_h:.1f} x {he_w:.1f} mm")
                print("  NOTE: this is the scanned/cropped canvas, not the tissue "
                      "bounding box, so it need not match the Xenium region "
                      "exactly. Treat a large mismatch as a prompt to check the "
                      "pixel size, not as proof of one.")
            except Exception:
                pass

    print("\n=== Summary ===")
    if problems:
        print(f"  {problems} blocking problem(s) -- fix before running the pipeline.")
    else:
        print("  No blocking problems. Next: run registration only (no nuclei source) "
              "and inspect qc_orientation.png before trusting anything.")
    return problems


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))

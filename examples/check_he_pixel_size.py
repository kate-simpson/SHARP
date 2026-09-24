"""Establish the H&E pixel size of one slide whose file doesn't declare it.

Some exports carry no resolution metadata. Hover-Next then falls back to its
own default (0.2425 um/px) when resampling to its training scale, while SHARP
needs the value set explicitly -- and a wrong one looks like a registration or
orientation failure rather than a scaling one.

Three independent sources are cross-checked:

1. **Declared** -- whatever the file says (often nothing, which is the problem).
2. **Implied lower bound** -- the platform's imaged region has a known physical
   size: the CosMx field-of-view grid in ``RunSummary``, or the Xenium
   morphology image. The H&E covers *at least* that region, so
   ``mpp >= imaged_extent_um / he_pixels``. A value below the bound is
   impossible, not merely suspect -- unless the H&E export was cropped to less
   than the imaged area.
3. **Plausible scanner values** -- 40x is ~0.25 um/px, 20x ~0.5, 10x ~1.0.
   Where the bound lands among these usually settles it.

Usage
-----
    python examples/check_he_pixel_size.py HE_FILE --cosmx-run CosMx/SAMPLE_A [--assumed MPP]
    python examples/check_he_pixel_size.py HE_FILE --xenium-dir data/xenium_run [--assumed MPP]

``--cosmx-run`` may be the run folder or a sample folder above an AtoMx export;
the run holding ``RunSummary`` is found beneath it. ``--assumed`` is the value
you intend to configure. The exit status is 1 when it is impossible.
"""

import argparse
from pathlib import Path

import pandas as pd

# Common whole-slide scanner pixel sizes, um/px.
SCANNER_MPP = {"40x": 0.25, "20x": 0.50, "10x": 1.00}

# Nuclei run roughly 5-10 um across; Hover-Next resamples to ~0.5 um/px, so
# anything much coarser leaves too few pixels per nucleus to segment.
NUCLEUS_UM = 7.0
HN_TARGET_MPP = 0.5


def segmentation_verdict(mpp: float) -> str:
    """Whether nuclei are resolvable at this pixel size."""
    px = NUCLEUS_UM / mpp
    if mpp <= HN_TARGET_MPP * 1.2:
        return f"OK -- a {NUCLEUS_UM:.0f} um nucleus spans {px:.0f} px"
    if mpp <= HN_TARGET_MPP * 2.5:
        return (f"MARGINAL -- a {NUCLEUS_UM:.0f} um nucleus spans only {px:.1f} px; "
                "expect degraded segmentation")
    return (f"TOO COARSE -- a {NUCLEUS_UM:.0f} um nucleus spans {px:.1f} px. "
            f"Hover-Next resamples to ~{HN_TARGET_MPP} um/px and cannot segment "
            "nuclei from this; you need a higher-resolution export.")


def he_dimensions(path: Path):
    """(width, height, n_levels, declared_mpp, source) for an H&E file."""
    from sharp.io_images import read_he_pixel_size_detail

    try:
        declared, source = read_he_pixel_size_detail(path)
    except Exception:
        declared, source = None, None
    w = h = levels = None
    try:
        import tifffile
        with tifffile.TiffFile(str(path)) as tf:
            series = tf.series[0]
            levels = len(series.levels) if hasattr(series, "levels") else 1
            spatial = [d for d in series.shape if d > 4]      # drop the channel axis
            if len(spatial) >= 2:
                h, w = spatial[0], spatial[1]
    except Exception as e:
        print(f"  (could not read dimensions: {e})")
    return w, h, levels, declared, source


def cosmx_extent_um(run_dir: Path):
    """Physical width/height of the CosMx FOV grid, in microns, and a note.

    Reads the FOV locations table in ``RunSummary``. Column naming varies
    across AtoMx versions, so match loosely and infer the unit from magnitudes.
    """
    rs = Path(run_dir) / "RunSummary"
    candidates = list(rs.glob("*FOV_Locations*.csv")) + list(rs.glob("latest.fovs.csv"))
    if not candidates:
        return None, "no *FOV_Locations.csv in RunSummary"
    try:
        df = pd.read_csv(candidates[0])
    except Exception as e:
        return None, f"unreadable FOV table: {e}"

    def pick(*names):
        for n in names:
            for c in df.columns:
                if c.strip().lower() == n:
                    return c
        for n in names:                       # loose fallback
            for c in df.columns:
                if n in c.strip().lower():
                    return c
        return None

    xc = pick("x_mm", "fovx", "x_global_px", "x")
    yc = pick("y_mm", "fovy", "y_global_px", "y")
    if xc is None or yc is None:
        return None, f"no x/y columns (saw {list(df.columns)[:8]})"
    x, y = df[xc].astype(float), df[yc].astype(float)
    span_x, span_y = x.max() - x.min(), y.max() - y.min()
    if span_x <= 0 and span_y <= 0:
        return None, "degenerate FOV extent"
    # Units: mm if the span is small, px if huge, else already um. One FOV is
    # ~0.5 mm across, so a multi-FOV run spans single-digit mm.
    biggest = max(span_x, span_y)
    if biggest < 50:
        scale, unit = 1000.0, "mm"
    elif biggest > 20000:                     # global pixels at 0.1203 um/px
        scale, unit = 0.1203, "px"
    else:
        scale, unit = 1.0, "um"
    # add one FOV (~0.5 mm): spans run corner to corner of the FOV origins
    extent = (span_x * scale + 500, span_y * scale + 500)
    return extent, f"CosMx FOV table ({unit}), {len(df)} FOVs"


def xenium_extent_um(xenium_dir: Path):
    """Physical width/height of the Xenium morphology image, in microns."""
    import tifffile
    from sharp.xenium import resolve_morphology_path, resolve_pixel_size

    try:
        path = resolve_morphology_path(Path(xenium_dir))
        mpp = resolve_pixel_size(Path(xenium_dir))
        with tifffile.TiffFile(str(path)) as tf:
            shape = tf.series[0].shape
    except Exception as e:
        return None, f"could not read the morphology image: {e}"
    h, w = shape[-2], shape[-1]
    return (w * mpp, h * mpp), f"Xenium morphology image, {w} x {h} px at {mpp} um/px"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("he", help="the H&E file")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--cosmx-run", help="CosMx run folder, or a sample folder above it")
    src.add_argument("--xenium-dir", help="Xenium output folder")
    ap.add_argument("--assumed", type=float, default=None,
                    help="the he_full_mpp you intend to configure")
    args = ap.parse_args(argv)

    he = Path(args.he)
    if not he.is_file():
        print(f"H&E file not found: {he}")
        return 2
    w, h, levels, declared, source = he_dimensions(he)
    print(f"file       : {he.name}")
    print(f"dimensions : {w} x {h} px" + (f", {levels} pyramid level(s)" if levels else ""))
    print("declared   : " + (f"{declared:.5f} um/px (from {source})" if declared
                             else "NOT DECLARED (no OME-XML, vendor header, or TIFF tags)"))

    extent, note = None, None
    if args.cosmx_run:
        base = Path(args.cosmx_run)
        if (base / "RunSummary").is_dir():
            run_dir = base
        else:
            from sharp.batch import find_atomx_run_dir
            run_dir = find_atomx_run_dir(base)[0]
        if run_dir is None:
            print("imaged     : no CosMx run with a RunSummary found; no bound")
        else:
            extent, note = cosmx_extent_um(run_dir)
    elif args.xenium_dir:
        extent, note = xenium_extent_um(args.xenium_dir)

    lower = None
    if extent is None:
        if note:
            print(f"imaged     : {note}; no bound")
    else:
        ex, ey = extent
        print(f"imaged     : ~{ex / 1000:.2f} x {ey / 1000:.2f} mm ({note})")
        if w and h:
            lower = max(ex / w, ey / h)
            print(f"bound      : H&E pixel size must be at least {lower:.4f} um/px")

    impossible = False
    if args.assumed is not None:
        if lower is not None and args.assumed < lower * 0.98:
            impossible = True
            verdict = f"IMPOSSIBLE: {args.assumed} is below the {lower:.4f} um/px bound"
        elif declared is not None and abs(declared - args.assumed) / declared > 0.02:
            verdict = (f"the file declares {declared:.5f}; use it unless the scanner "
                       "record says otherwise")
        else:
            verdict = f"{args.assumed} is consistent with the evidence"
        print(f"VERDICT    : {verdict}")

    best = declared
    if best is None and lower is not None:
        fits = {k: v for k, v in SCANNER_MPP.items() if v >= lower * 0.98}
        if fits:
            name, best = min(fits.items(), key=lambda kv: kv[1])
            print(f"candidate  : {name} = {best} um/px, the finest common scanner "
                  "setting consistent with the bound; confirm with the scanner record")
        else:
            best = lower
    if best:
        print(f"SEGMENTATION: {segmentation_verdict(best)}")
    return 1 if impossible else 0


if __name__ == "__main__":
    raise SystemExit(main())

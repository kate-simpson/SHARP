"""Xenium input handling: morphology image, boundary rasterization, metadata.

Xenium differs from CosMx in three ways that matter to this pipeline:

1. The DAPI image is a pyramidal OME-TIFF (``morphology_focus.ome.tif``), not a
   zarr group, so it loads through the same ``tifffile`` path already used for
   the H&E rather than through ``zarr.open``.
2. **There is no label raster.** Xenium ships polygon vertices
   (``nucleus_boundaries.csv.gz`` / ``cell_boundaries.csv.gz``) and nothing
   pre-rasterized, so we build the label image ourselves. Vertices are in
   microns in the same coordinate frame as the morphology image -- no y-flip
   and no per-FOV stitching offset, which is the one place Xenium is markedly
   easier than CosMx.
3. Cell IDs are opaque strings (``aaabbbcc-1``), not derivable from the raster
   value, so the rasterizer returns an explicit ``{int: cell_id}`` map that
   :class:`sharp.labels.LookupDecoder` consumes.

Nucleus boundaries are the default rasterization source: Hover-Next and similar detectors
detect *nuclei*, so nucleus polygons give a tighter, less collision-prone
match than whole-cell polygons.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import tifffile
from skimage import transform

from .io_images import percentile_normalize

# Nominal Xenium morphology pixel sizes, used only as a last-resort fallback
# when neither experiment.xenium nor the OME-XML declares one.
XENIUM_MPP_FALLBACK = 0.2125

def _parquet_available() -> bool:
    """True if pandas can actually read parquet in this environment."""
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        try:
            import fastparquet  # noqa: F401
            return True
        except ImportError:
            return False


BOUNDARY_FILES = {
    "nucleus": "nucleus_boundaries.csv.gz",
    "cell": "cell_boundaries.csv.gz",
}

MORPHOLOGY_CANDIDATES = (
    "morphology_focus.ome.tif",
    "morphology_focus/morphology_focus_0000.ome.tif",
    "morphology.ome.tif",
    "morphology_mip.ome.tif",
)


# --------------------------------------------------------------------------- #
# run metadata
# --------------------------------------------------------------------------- #
def read_experiment(xenium_dir: Path) -> Dict:
    """Load ``experiment.xenium`` (JSON run metadata). Returns {} if absent."""
    path = Path(xenium_dir) / "experiment.xenium"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def resolve_pixel_size(xenium_dir: Path, override: Optional[float] = None) -> float:
    """Determine the morphology image's microns-per-pixel.

    Priority: explicit ``override`` > ``experiment.xenium`` > OME-XML in the
    morphology TIFF > :data:`XENIUM_MPP_FALLBACK`. Prefer letting this resolve
    itself; hard-coding 0.2125 is wrong for original-Xenium runs (0.2138) and
    silently rescales everything downstream.
    """
    if override is not None:
        return float(override)

    exp = read_experiment(xenium_dir)
    for key in ("pixel_size", "pixel_size_um", "morphology_pixel_size"):
        if key in exp:
            return float(exp[key])

    try:
        path = resolve_morphology_path(xenium_dir)
        with tifffile.TiffFile(path) as tif:
            ome = tif.ome_metadata
        if ome:
            import re

            m = re.search(r'PhysicalSizeX="([0-9.]+)"', ome)
            if m:
                return float(m.group(1))
    except Exception:
        pass

    return XENIUM_MPP_FALLBACK


def resolve_morphology_path(xenium_dir: Path) -> Path:
    """Find the DAPI/morphology OME-TIFF inside a Xenium output folder."""
    xenium_dir = Path(xenium_dir)
    for name in MORPHOLOGY_CANDIDATES:
        cand = xenium_dir / name
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"No morphology image found in {xenium_dir}. Looked for: "
        + ", ".join(MORPHOLOGY_CANDIDATES)
        + ". Pass an explicit path via RegistrationConfig(xenium_morphology=...)."
    )


def resolve_boundaries_path(xenium_dir: Path, which: str = "nucleus") -> Path:
    """Find the boundary CSV for ``which`` in {'nucleus', 'cell'}."""
    if which not in BOUNDARY_FILES:
        raise ValueError(f"boundaries must be 'nucleus' or 'cell', got {which!r}")
    xenium_dir = Path(xenium_dir)
    name = BOUNDARY_FILES[which]
    # Prefer parquet when we can actually read it: recent Xenium Ranger ships
    # .parquet alongside .csv.gz with identical content, and for a ~10M-row
    # boundaries table it loads far faster and with less peak memory. But the
    # parquet engine (pyarrow/fastparquet) is an optional dependency, so fall
    # back to CSV rather than failing on installs that lack it.
    parquet = xenium_dir / name.replace(".csv.gz", ".parquet")
    csvs = (xenium_dir / name, xenium_dir / name.replace(".gz", ""))
    candidates = (parquet,) + csvs if _parquet_available() else csvs + (parquet,)
    for cand in candidates:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"No {which} boundaries found in {xenium_dir}; looked for "
        + ", ".join(c.name for c in candidates)
    )


# --------------------------------------------------------------------------- #
# morphology (DAPI) image
# --------------------------------------------------------------------------- #
def load_morphology(
    path: Path,
    xenium_mpp: float,
    work_mpp: float,
    channel: int = 0,
) -> Tuple[np.ndarray, int, float]:
    """Load the morphology pyramid at the level nearest ``work_mpp``.

    Returns ``(dna, level_used, src_mpp)`` with ``dna`` percentile-normalized to
    [0, 1] at exactly ``work_mpp``. ``channel`` selects the DAPI plane for
    multi-channel Xenium 5K / multimodal-segmentation morphology stacks, where
    channel 0 is DAPI by convention.
    """
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        n_levels = len(series.levels)
        best_level, best_diff = 0, np.inf
        for i in range(n_levels):
            eff = xenium_mpp * (2 ** i)
            if abs(eff - work_mpp) < best_diff:
                best_diff, best_level = abs(eff - work_mpp), i
        arr = series.levels[best_level].asarray()
    src_mpp = xenium_mpp * (2 ** best_level)

    arr = np.squeeze(arr)
    if arr.ndim == 3:
        # multi-channel morphology: take the requested plane (channel-first or
        # channel-last, whichever axis is the short one)
        ch_axis = int(np.argmin(arr.shape))
        arr = np.take(arr, channel, axis=ch_axis)
    arr = arr.astype(np.float32)

    scale = src_mpp / work_mpp
    new_shape = (
        int(round(arr.shape[0] * scale)),
        int(round(arr.shape[1] * scale)),
    )
    dna = transform.resize(
        arr, new_shape, order=1, anti_aliasing=True, preserve_range=True
    ).astype(np.float32)
    return percentile_normalize(dna), best_level, src_mpp


# --------------------------------------------------------------------------- #
# polygon -> label raster
# --------------------------------------------------------------------------- #
def read_boundaries(path: Path) -> pd.DataFrame:
    """Read a Xenium boundaries table (csv.gz or parquet) with normalized cols.

    Returns columns ``cell_id``, ``vertex_x``, ``vertex_y`` (microns).
    """
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)

    # Be tolerant of naming variants across Xenium Ranger versions, but pick
    # exactly ONE source column per target. Xenium Ranger >= 2.0 ships both
    # `cell_id` and `label_id` in the boundaries table; mapping both onto
    # `cell_id` would produce duplicate columns, and every later `df["cell_id"]`
    # would return a DataFrame instead of a Series.
    aliases = {
        "cell_id": ("cell_id", "label_id"),
        "vertex_x": ("vertex_x", "x"),
        "vertex_y": ("vertex_y", "y"),
    }
    lower_map = {}
    for col in df.columns:
        lower_map.setdefault(str(col).lower(), col)

    rename = {}
    missing = []
    for target, candidates in aliases.items():
        # first candidate present wins, so a real `cell_id` beats `label_id`
        src = next((lower_map[c] for c in candidates if c in lower_map), None)
        if src is None:
            missing.append(target)
        else:
            rename[src] = target

    if missing:
        raise ValueError(
            f"{path.name} is missing expected column(s) {sorted(missing)}; "
            f"found {list(df.columns)}"
        )

    out = df[list(rename.keys())].rename(columns=rename)
    return out[["cell_id", "vertex_x", "vertex_y"]]


def rasterize_boundaries(
    boundaries: pd.DataFrame,
    work_mpp: float,
    shape: Optional[Tuple[int, int]] = None,
    min_area_px: int = 1,
) -> Tuple[np.ndarray, Dict[int, str]]:
    """Rasterize polygon boundaries into a label image at ``work_mpp``.

    Parameters
    ----------
    boundaries:
        Frame from :func:`read_boundaries` (vertices in microns).
    work_mpp:
        Working resolution. Vertices are divided by this to get pixels.
    shape:
        Target ``(H, W)``. Normally the morphology image's working-resolution
        shape, so labels and DAPI share a frame exactly. If ``None``, the
        polygon bounding box is used (only sensible for standalone testing).
    min_area_px:
        Polygons that rasterize to fewer than this many pixels are still
        recorded in the returned map but may contribute no pixels; this only
        guards against degenerate rings.

    Returns
    -------
    (labels, int_to_cell_id):
        ``labels`` is uint32 with sequential integers starting at 1;
        ``int_to_cell_id`` maps those integers to Xenium ``cell_id`` values.

    Notes
    -----
    Polygons are drawn in order, so where nucleus polygons touch, later cells
    win the shared boundary pixels. At a 1 um working resolution, disagreement
    is confined to a one-pixel rim and does not affect centroid-in-polygon
    matching in practice. Rasterizing at a finer ``work_mpp`` shrinks it
    further at the cost of memory.
    """
    from skimage.draw import polygon as sk_polygon

    if len(boundaries) == 0:
        raise ValueError("Empty boundaries table -- nothing to rasterize.")

    px = boundaries["vertex_x"].to_numpy(dtype=np.float64) / work_mpp
    py = boundaries["vertex_y"].to_numpy(dtype=np.float64) / work_mpp

    if shape is None:
        H = int(np.ceil(py.max())) + 1
        W = int(np.ceil(px.max())) + 1
    else:
        H, W = int(shape[0]), int(shape[1])

    labels = np.zeros((H, W), dtype=np.uint32)
    int_to_cell_id: Dict[int, str] = {}

    # groupby preserves each polygon's vertex order, which sk_polygon needs
    cell_ids = boundaries["cell_id"].to_numpy()
    order = np.argsort(cell_ids, kind="stable")
    sorted_ids = cell_ids[order]
    sx, sy = px[order], py[order]
    # boundaries of each contiguous run of the same cell_id
    starts = np.flatnonzero(np.r_[True, sorted_ids[1:] != sorted_ids[:-1]])
    ends = np.r_[starts[1:], len(sorted_ids)]

    for code, (s, e) in enumerate(zip(starts, ends), start=1):
        cid = sorted_ids[s]
        rr, cc = sk_polygon(sy[s:e], sx[s:e], shape=(H, W))
        if rr.size >= min_area_px:
            labels[rr, cc] = code
        int_to_cell_id[code] = cid

    return labels, int_to_cell_id


# --------------------------------------------------------------------------- #
# cells.csv.gz metadata
# --------------------------------------------------------------------------- #
DEFAULT_XENIUM_META_COLUMNS = [
    "x_centroid", "y_centroid", "transcript_counts", "control_probe_counts",
    "total_counts", "cell_area", "nucleus_area",
]


def load_cells_metadata(path: Path) -> pd.DataFrame:
    """Read ``cells.csv.gz`` (or .parquet) and normalize the id column name.

    The returned frame carries ``cell_ID`` (capitalized, matching the CosMx
    convention used throughout the package) alongside every original column.
    """
    path = Path(path)
    if path.suffix == ".parquet":
        meta = pd.read_parquet(path)
    else:
        meta = pd.read_csv(path)
    if "cell_id" in meta.columns and "cell_ID" not in meta.columns:
        meta["cell_ID"] = meta["cell_id"]
    return meta


# --------------------------------------------------------------------------- #
# one-shot loader
# --------------------------------------------------------------------------- #
@dataclass
class XeniumInputs:
    """Everything the pipeline needs from a Xenium run, at working resolution."""

    dna: np.ndarray
    labels: np.ndarray
    int_to_cell_id: Dict[int, str]
    level_used: int
    src_mpp: float
    xenium_mpp: float
    boundaries_used: str


def load_xenium(
    xenium_dir: Path,
    work_mpp: float,
    boundaries: str = "nucleus",
    xenium_mpp: Optional[float] = None,
    morphology_path: Optional[Path] = None,
    boundaries_path: Optional[Path] = None,
    channel: int = 0,
) -> XeniumInputs:
    """Load Xenium DAPI + a rasterized label image at ``work_mpp``.

    This is the Xenium analogue of :func:`sharp.io_images.load_cosmx`, and
    returns arrays in the same shapes and dtypes so everything downstream is
    identical.
    """
    xenium_dir = Path(xenium_dir)
    mpp = resolve_pixel_size(xenium_dir, xenium_mpp)
    morph = Path(morphology_path) if morphology_path else resolve_morphology_path(xenium_dir)
    bounds = (
        Path(boundaries_path)
        if boundaries_path
        else resolve_boundaries_path(xenium_dir, boundaries)
    )

    dna, level_used, src_mpp = load_morphology(morph, mpp, work_mpp, channel=channel)
    bdf = read_boundaries(bounds)
    labels, lut = rasterize_boundaries(bdf, work_mpp, shape=dna.shape)

    return XeniumInputs(
        dna=dna,
        labels=labels,
        int_to_cell_id=lut,
        level_used=level_used,
        src_mpp=src_mpp,
        xenium_mpp=mpp,
        boundaries_used=boundaries,
    )

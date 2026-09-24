"""Nucleus centroids: load (Hover-Next or any points table), orient into the
platform frame, warp, decode, join."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.draw import disk

from .labels import LabelDecoder, SzudzikDecoder
from .registration import warp_image

try:
    import ants
except ImportError:  # pragma: no cover
    ants = None


# --------------------------------------------------------------------------- #
# load
# --------------------------------------------------------------------------- #
def load_hovernext(
    hovernext_dir: Path,
    class_files: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Concatenate per-class Hover-Next TSVs into one dataframe.

    Adds ``hovernext_class`` (the class label) and a stable ``hovernext_id``.

    ``class_files=None`` (the default since v0.9.4) discovers the classes by
    globbing ``pred_*.tsv``, so the loader is checkpoint agnostic -- Lizard,
    PanNuke, or anything trained later. Pass an explicit ``{class: filename}``
    map to pin a vocabulary; missing files are then skipped with a warning
    rather than raising, since Hover-Next omits classes with zero detections.
    """
    from .hovernext import discover_class_files

    hovernext_dir = Path(hovernext_dir)
    discovered = class_files is None
    if discovered:
        class_files = discover_class_files(hovernext_dir)
        if not class_files:
            raise FileNotFoundError(
                f"No pred_*.tsv files found in {hovernext_dir}. Expected "
                "Hover-Next output named like 'pred_<class>.tsv'."
            )

    frames = []
    for cls, fname in class_files.items():
        path = hovernext_dir / fname
        if not path.exists():
            # Only reachable with an explicit map; discovery only yields files
            # that exist.
            print(f"  WARNING: missing {path}")
            continue
        d = pd.read_csv(path, sep="\t")
        d["hovernext_class"] = cls
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"No Hover-Next class files found in {hovernext_dir}")
    hn = pd.concat(frames, ignore_index=True)
    hn["hovernext_id"] = [f"hn_{i}" for i in range(len(hn))]
    return hn


def load_points(
    path,
    x_col: str = "x",
    y_col: str = "y",
    class_col: Optional[str] = None,
    id_col: Optional[str] = None,
    *,
    sep: Optional[str] = None,
    unclassified_label: str = "nucleus",
) -> pd.DataFrame:
    """Load nucleus centroids from a table written by any detector.

    One row per nucleus. ``x_col`` / ``y_col`` must hold each centroid in
    FULL-RESOLUTION H&E pixel coordinates: the frame of ``he_full_mpp``, and
    the frame Hover-Next reports in. A table written at a pyramid level, or in
    microns, has to be converted to full-resolution pixels first.

    ``class_col`` names a column of per-nucleus classes; omit it for an
    unclassified table and every nucleus is labelled ``unclassified_label``.
    ``id_col`` names a column of per-nucleus identifiers to carry into the
    matched output; omit it and ids ``pt_0``, ``pt_1``, ... are generated.
    Every other column is kept.

    ``.parquet`` is read with pandas' parquet engine, ``.tsv`` / ``.txt`` as
    tab-separated, anything else as comma-separated unless ``sep`` is given.
    Compressed text such as ``.csv.gz`` is handled by pandas.

    Returns the same schema as the Hover-Next loader, so the rest of the
    pipeline is unchanged: ``x``, ``y``, ``nucleus_class``, ``nucleus_id``,
    ``source="points"``, and the ``hovernext_class`` / ``hovernext_id``
    aliases that the warping and QC steps key on.

    Example, for a centroid table with columns ``x, y, cell_class, object_id``
    (extra columns such as instance areas are carried along untouched)::

        nuclei = load_points("centroids.csv", class_col="cell_class",
                             id_col="object_id")
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"points table not found: {path}")
    name = path.name.lower()
    if name.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        if sep is None:
            tab = name.endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz"))
            sep = "\t" if tab else ","
        df = pd.read_csv(path, sep=sep)

    wanted = [c for c in (x_col, y_col, class_col, id_col) if c is not None]
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise KeyError(
            f"{path.name} has no column(s) {missing}; its columns are "
            f"{list(df.columns)}"
        )
    for target, src in (("x", x_col), ("y", y_col)):
        if src != target and target in df.columns:
            raise ValueError(
                f"{path.name} already has a {target!r} column, so {src!r} cannot "
                f"become the {target} coordinate. Rename one of them first."
            )

    df = df.copy()
    xs = pd.to_numeric(df[x_col], errors="coerce")
    ys = pd.to_numeric(df[y_col], errors="coerce")
    bad = xs.isna() | ys.isna()
    if bad.any():
        warnings.warn(
            f"{path.name}: dropping {int(bad.sum())} row(s) with missing or "
            "non-numeric coordinates"
        )
        df, xs, ys = df.loc[~bad], xs[~bad], ys[~bad]
    if not len(df):
        raise ValueError(f"{path.name} contains no usable centroids")
    df["x"] = xs.astype(np.float64)
    df["y"] = ys.astype(np.float64)

    if class_col is None:
        df["nucleus_class"] = unclassified_label
    else:
        cls = df[class_col]
        df["nucleus_class"] = cls.where(cls.notna(), unclassified_label).astype(str)

    if id_col is None:
        df["nucleus_id"] = [f"pt_{i}" for i in range(len(df))]
    else:
        ids = df[id_col].astype(str)
        n_dup = int(ids.duplicated().sum())
        if n_dup:
            warnings.warn(
                f"{path.name}: {n_dup} duplicate value(s) in {id_col!r}; they are "
                "carried into the output as given"
            )
        df["nucleus_id"] = ids

    df["source"] = "points"
    df["hovernext_class"] = df["nucleus_class"]
    df["hovernext_id"] = df["nucleus_id"]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# orient HN points to match the oriented H&E, then scale into working pixels
# --------------------------------------------------------------------------- #
def _orient_point_mapping(
    x: np.ndarray, y: np.ndarray, H: int, W: int, rot90_k: int, fliplr: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Map point coords through ``np.rot90(k)`` then optional ``np.fliplr``.

    ``(x, y)`` are column/row coordinates in an image of shape ``(H, W)``.
    Returns the coordinates in the transformed image. Derived by brute-force
    index tracking and verified against the actual array ops in the test suite
    for all eight orientations.
    """
    k = rot90_k % 4
    if k == 0:
        row, col, w_out = y, x, W
    elif k == 1:
        row, col, w_out = (W - 1 - x), y, H
    elif k == 2:
        row, col, w_out = (H - 1 - y), (W - 1 - x), W
    else:  # k == 3
        row, col, w_out = x, (H - 1 - y), H
    if fliplr:
        col = w_out - 1 - col
    return col, row


def orient_points_to_moving(
    hn_x_raw: np.ndarray,
    hn_y_raw: np.ndarray,
    he_rgb_oriented_shape: Tuple[int, int, int],
    he_pyramid_downsample: int,
    he_level_used: int,
    he_full_mpp: float,
    work_mpp: float,
    rot90_k: int = 1,
    fliplr: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map raw full-res H&E centroid coordinates into the moving (hematoxylin)
    working-pixel frame.

    All eight ``rot90_k`` x ``fliplr`` combinations are supported; the mapping
    must stay in lockstep with the image orientation applied in
    :func:`sharp.io_images.load_he`, or points and pixels silently diverge.
    """
    k = rot90_k % 4
    level_scale = he_pyramid_downsample ** he_level_used

    # `he_rgb_oriented_shape` is the shape AFTER orientation, at the chosen
    # pyramid level. Recover the pre-rotation full-resolution (H, W): odd
    # multiples of 90 degrees swap the axes, even ones don't.
    oriented_h, oriented_w = he_rgb_oriented_shape[0], he_rgb_oriented_shape[1]
    if k % 2 == 1:
        H_full_orig = oriented_w * level_scale
        W_full_orig = oriented_h * level_scale
    else:
        H_full_orig = oriented_h * level_scale
        W_full_orig = oriented_w * level_scale

    hn_x_raw = np.asarray(hn_x_raw, dtype=np.float64)
    hn_y_raw = np.asarray(hn_y_raw, dtype=np.float64)
    if hn_x_raw.max() >= W_full_orig or hn_y_raw.max() >= H_full_orig:
        raise ValueError(
            f"Nucleus coordinates exceed the inferred H&E dimensions "
            f"(x max {hn_x_raw.max():.0f} vs W {W_full_orig}, "
            f"y max {hn_y_raw.max():.0f} vs H {H_full_orig}). Check "
            "he_full_mpp, he_pyramid_downsample, and the orientation."
        )

    x_orient, y_orient = _orient_point_mapping(
        hn_x_raw, hn_y_raw, H_full_orig, W_full_orig, k, fliplr
    )
    scale = he_full_mpp / work_mpp
    return x_orient * scale, y_orient * scale


# --------------------------------------------------------------------------- #
# centroid-image-warp trick
# --------------------------------------------------------------------------- #
@dataclass
class CentroidFrameCheck:
    """How the mapped centroids sit on the H&E tissue (see :func:`check_centroid_frame`)."""

    n_points: int
    frac_on_tissue: float
    extent_ratio_x: float      # centroid extent / H&E tissue extent, per axis
    extent_ratio_y: float
    suspicious: bool
    message: str
    tissue_area_px: int = 0    # H&E tissue mask area, moving-frame pixels

    def to_dict(self) -> Dict:
        return {k: getattr(self, k) for k in (
            "n_points", "frac_on_tissue", "extent_ratio_x", "extent_ratio_y",
            "suspicious", "message", "tissue_area_px",
        )}


def _central_extent(profile: np.ndarray, lo: float = 0.01, hi: float = 0.99) -> float:
    """Width of the central ``lo``-``hi`` mass of a 1-D profile, in pixels."""
    c = np.cumsum(profile, dtype=np.float64)
    if c.size == 0 or c[-1] <= 0:
        return 0.0
    return float(max(np.searchsorted(c, hi * c[-1]) - np.searchsorted(c, lo * c[-1]), 1))


def check_centroid_frame(
    hematoxylin: np.ndarray,
    x_moving: np.ndarray,
    y_moving: np.ndarray,
    *,
    warn: bool = True,
) -> CentroidFrameCheck:
    """Numeric companion to the centroids-on-tissue plot.

    Nuclei are detected on tissue, so after mapping into the moving frame
    (:func:`orient_points_to_moving`) their extent should match the
    hematoxylin's tissue extent and most should land on tissue. Coordinates
    written at a pyramid level, or in other units, cover a *consistent
    fraction* of the tissue extent in both axes -- the signature flagged here.
    Extents use the 1st-99th percentiles, so stray detections and specks do not
    decide the result; a whole-slide scan with a small biopsy is not penalized,
    because the comparison is against tissue, not the image frame.
    """
    from .alignment_qc import tissue_mask

    x = np.asarray(x_moving, dtype=float)
    y = np.asarray(y_moving, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    tissue = tissue_mask(hematoxylin, method="otsu")
    H, W = tissue.shape

    xi, yi = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    inb = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    on = np.zeros(x.size, dtype=bool)
    on[inb] = tissue[yi[inb], xi[inb]]
    frac_on = float(on.mean()) if x.size else 0.0

    tx, ty = _central_extent(tissue.sum(axis=0)), _central_extent(tissue.sum(axis=1))
    if x.size >= 2 and tx > 0 and ty > 0:
        rx = float(np.percentile(x, 99) - np.percentile(x, 1)) / tx
        ry = float(np.percentile(y, 99) - np.percentile(y, 1)) / ty
    else:
        rx = ry = float("nan")

    msgs = []
    consistent = np.isfinite(rx) and abs(rx - ry) <= 0.25 * max(rx, ry)
    if consistent and ((rx < 0.7 and ry < 0.7) or (rx > 1.4 and ry > 1.4)):
        msgs.append(
            f"centroids span {rx:.0%} x {ry:.0%} of the H&E tissue extent, a "
            "consistent fraction in both axes: the signature of coordinates "
            "written at a pyramid level or in other units, not full-resolution "
            "pixels"
        )
    if x.size and frac_on < 0.5:
        msgs.append(
            f"only {frac_on:.0%} of centroids land on H&E tissue: check the "
            "orientation and the coordinate frame"
        )
    message = "; ".join(msgs)
    if warn and msgs:
        warnings.warn(message + " (Troubleshooting 10).", stacklevel=2)
    return CentroidFrameCheck(
        n_points=int(x.size), frac_on_tissue=round(frac_on, 4),
        extent_ratio_x=round(rx, 3), extent_ratio_y=round(ry, 3),
        suspicious=bool(msgs), message=message,
        tissue_area_px=int(tissue.sum()),
    )


@dataclass
class WarpedCentroids:
    """Result of warping nucleus centroids into the platform's working-pixel frame."""

    df: pd.DataFrame          # one row per recovered centroid
    n_input: int
    n_in_bounds: int
    n_recovered: int


def warp_centroids(
    hovernext: pd.DataFrame,
    hn_x_moving: np.ndarray,
    hn_y_moving: np.ndarray,
    hn_x_raw: Optional[np.ndarray] = None,
    hn_y_raw: Optional[np.ndarray] = None,
    *,
    moving_shape: Tuple[int, int],
    fixed_img: np.ndarray,
    moving_img: np.ndarray,
    transformlist: List[str],
    work_mpp: float,
    radius: int = 2,
) -> WarpedCentroids:
    """Warp centroids by rasterizing them as integer IDs, applying the SyN
    forward transform (nearest-neighbor), and recovering centers of mass.

    This mirrors warping the H&E image itself, so points and pixels stay
    consistent. ``hn_x_raw`` / ``hn_y_raw`` are the original full-resolution
    H&E coordinates carried into the output as ``he_x_raw`` / ``he_y_raw``;
    they default to the table's own ``x`` / ``y`` columns.
    """
    if hn_x_raw is None:
        hn_x_raw = hovernext["x"].to_numpy(dtype=float)
    if hn_y_raw is None:
        hn_y_raw = hovernext["y"].to_numpy(dtype=float)
    if ants is None:
        raise ImportError("antspyx is required for centroid warping.")

    Hm, Wm = moving_shape
    valid = (
        (hn_x_moving >= 0) & (hn_x_moving < Wm)
        & (hn_y_moving >= 0) & (hn_y_moving < Hm)
    )
    if not valid.any():
        raise ValueError(
            f"none of the {valid.size} centroids falls inside the moving image "
            f"({Hm} x {Wm} px): check the coordinate frame and the orientation "
            "(Troubleshooting 10)."
        )
    vx, vy = hn_x_moving[valid], hn_y_moving[valid]
    vids = hovernext["hovernext_id"].values[valid]
    vclasses = hovernext["hovernext_class"].values[valid]
    v_xraw = np.asarray(hn_x_raw)[valid]
    v_yraw = np.asarray(hn_y_raw)[valid]

    centroid_id_img = np.zeros((Hm, Wm), dtype=np.int32)
    for i, (xpx, ypx) in enumerate(zip(vx, vy)):
        # round, don't truncate: stamping the disk a pixel down-and-left of the
        # centroid carries that bias through the warp into every recovered
        # position, and on into the label lookup
        rr, cc = disk((int(round(float(ypx))), int(round(float(xpx)))),
                      radius=radius, shape=centroid_id_img.shape)
        centroid_id_img[rr, cc] = i + 1

    moving = ants.from_numpy(
        moving_img.astype(np.float32), spacing=(work_mpp, work_mpp)
    )
    fixed = ants.from_numpy(
        fixed_img.astype(np.float32), spacing=(work_mpp, work_mpp)
    )
    mv_centroid = ants.from_numpy(
        centroid_id_img.astype(np.float32),
        spacing=moving.spacing, origin=moving.origin, direction=moving.direction,
    )
    warped = ants.apply_transforms(
        fixed=fixed, moving=mv_centroid,
        transformlist=transformlist, interpolator="nearestNeighbor",
    ).numpy().astype(np.int32)

    ids_present = np.unique(warped[warped > 0])
    if ids_present.size == 0:
        raise RuntimeError(
            f"none of the {int(valid.sum())} in-bounds centroids survived the "
            "warp: the transform maps the H&E away from the nuclear stain, so "
            "the registration has failed. Check qc_overlay_syn.png and the "
            "translation seed before anything downstream (Troubleshooting 9)."
        )
    coms = ndimage.center_of_mass(
        np.ones_like(warped), labels=warped, index=ids_present
    )
    coms = np.asarray(coms)
    # coms columns are (row=y, col=x)
    positions_xy = np.stack([coms[:, 1], coms[:, 0]], axis=1)

    idx = ids_present - 1
    df = pd.DataFrame(
        {
            "hovernext_id": vids[idx],
            "hovernext_class": vclasses[idx],
            "he_x_raw": v_xraw[idx],
            "he_y_raw": v_yraw[idx],
            "warped_x_workpx": positions_xy[:, 0],
            "warped_y_workpx": positions_xy[:, 1],
        }
    )
    return WarpedCentroids(
        df=df,
        n_input=len(hovernext),
        n_in_bounds=int(valid.sum()),
        n_recovered=len(df),
    )


# --------------------------------------------------------------------------- #
# read labels + decode + join metadata
# --------------------------------------------------------------------------- #
def read_labvals(warped_df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Read the label value under each warped centroid (0 where out of bounds).

    Coordinates are rounded to the nearest pixel, not truncated. Truncation is
    a floor for positive coordinates, so every centroid would sample the pixel
    down and to the left of the one it sits in -- a systematic half-pixel bias
    that loses matches near cell edges instead of averaging out.
    """
    Hp, Wp = labels.shape
    xpx = np.rint(warped_df["warped_x_workpx"].values).astype(np.int64)
    ypx = np.rint(warped_df["warped_y_workpx"].values).astype(np.int64)
    in_bounds = (xpx >= 0) & (xpx < Wp) & (ypx >= 0) & (ypx < Hp)

    labvals = np.zeros(len(warped_df), dtype=np.int64)
    labvals[in_bounds] = labels[ypx[in_bounds], xpx[in_bounds]].astype(np.int64)
    out = warped_df.copy()
    out["labVal"] = labvals
    return out


def decode_cell_ids(
    warped_df: pd.DataFrame,
    decoder=None,
    *,
    slide_id: Optional[int] = None,
) -> pd.DataFrame:
    """Add ``cell_ID`` (and ``fov`` where the platform has one) to ``warped_df``.

    Parameters
    ----------
    decoder:
        A :class:`sharp.labels.LabelDecoder`. For backwards compatibility an
        ``int`` is accepted and treated as a CosMx ``slide_id``, i.e.
        ``decode_cell_ids(df, slide_id=1)`` still works.
    """
    if decoder is None:
        if slide_id is None:
            raise TypeError("decode_cell_ids needs a decoder (or a CosMx slide_id)")
        decoder = SzudzikDecoder(slide_id=int(slide_id))
    if isinstance(decoder, (int, np.integer)):
        decoder = SzudzikDecoder(slide_id=int(decoder))
    if not isinstance(decoder, LabelDecoder):
        raise TypeError(
            f"decode_cell_ids expects a LabelDecoder (or an int slide_id), got "
            f"{type(decoder).__name__}"
        )

    decoded = decoder.decode(warped_df["labVal"].values)
    out = warped_df.copy()
    for col in decoded.columns:
        # Assign as an index-aligned Series carrying its own dtype. Assigning a
        # bare object ndarray would let pandas coerce the unmatched `None`
        # cell_IDs to NaN, which silently changes `is None` checks in existing
        # downstream code.
        out[col] = pd.Series(
            decoded[col].values, index=out.index, dtype=decoded[col].dtype
        )
    if decoder.has_fov:
        # legacy alias kept so existing CosMx analysis scripts keep working
        out["cosmx_cell_local"] = decoded["cell_local"].values
    return out


# CosMx metadata columns worth carrying into the matched output.
DEFAULT_META_COLUMNS = [
    "predicted_celltype", "sample", "fov", "x_slide_mm", "y_slide_mm",
    "Area.um2", "nCount_RNA", "nFeature_RNA",
]

# Xenium cells.csv.gz equivalents. Xenium ships no cell type of its own, so
# `predicted_celltype` only appears if you join your own annotation table.
XENIUM_META_COLUMNS = [
    "predicted_celltype", "sample", "x_centroid", "y_centroid",
    "cell_area", "nucleus_area", "transcript_counts", "total_counts",
    "control_probe_counts", "segmentation_method",
]


def meta_columns_for(platform: str) -> List[str]:
    """Default metadata columns to keep, per platform."""
    return list(XENIUM_META_COLUMNS if platform == "xenium" else DEFAULT_META_COLUMNS)


def join_metadata(
    warped_df: pd.DataFrame,
    meta: pd.DataFrame,
    columns: Optional[List[str]] = None,
    cell_id_col: str = "cell_ID",
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Left-join the platform's per-cell metadata onto the decoded centroids.

    The key is ``cell_ID`` alone, so ``meta`` must hold one row per cell *of
    this run*. A pooled export covering several runs breaks that: CosMx field
    and cell numbers restart with every run, and a pooled table often carries
    one slide number throughout, so the same ``cell_ID`` appears many times. A
    left join against it multiplies rows silently, turning 184k matched cells
    into 733k in one cohort, and every downstream count inherits the inflation.

    ``strict`` (default) therefore refuses to join a table whose identifiers
    are not unique, and refuses one that matches nothing at all. Scope the
    metadata to the run first: set ``slide_tissue_name`` on the config
    (``sample_token`` derives it), or filter the table yourself. Rows that are
    exact duplicates across the kept columns are collapsed rather than refused.
    """
    columns = columns or DEFAULT_META_COLUMNS
    keep = [cell_id_col] + [c for c in columns if c in meta.columns]
    meta_slim = meta[keep].rename(columns={"fov": "meta_fov"}).drop_duplicates()

    if strict:
        dup = meta_slim[cell_id_col].duplicated(keep=False)
        if dup.any():
            worst = meta_slim.loc[dup, cell_id_col].value_counts()
            raise ValueError(
                f"the metadata holds {int(dup.sum())} rows sharing "
                f"{int(worst.size)} {cell_id_col} values (e.g. "
                f"{worst.index[0]!r} appears {int(worst.iloc[0])} times), so a "
                f"left join on {cell_id_col} would multiply the matched table "
                "by those counts. Scope the metadata to this run before "
                "joining: set slide_tissue_name on the config (sample_token "
                "derives it), or filter the table to this run's rows."
            )
        decoded = (warped_df[cell_id_col].dropna()
                   if cell_id_col in warped_df.columns else pd.Series(dtype=object))
        if len(decoded) and len(meta_slim) and not decoded.isin(
                set(meta_slim[cell_id_col])).any():
            raise ValueError(
                f"none of the {decoded.nunique()} decoded {cell_id_col} values "
                f"appear in the metadata (decoded {decoded.iloc[0]!r}, metadata "
                f"{meta_slim[cell_id_col].iloc[0]!r}). The slide number in a "
                "decoded identifier comes from config.slide_id, and it must "
                "match the slide numbering in the metadata; the metadata must "
                "also cover this run."
            )

    out = warped_df.merge(meta_slim, on=cell_id_col, how="left", suffixes=("", "_meta"))
    if strict and len(out) != len(warped_df):
        raise RuntimeError(
            f"the metadata join changed the row count ({len(warped_df)} -> "
            f"{len(out)}): the metadata is not one row per cell."
        )
    return out


# Union of both platforms' columns; build_final_dataframe keeps only those
# actually present, so one list serves CosMx and Xenium alike.
DEFAULT_FINAL_COLUMNS = [
    "nucleus_id", "nucleus_class",
    "hovernext_id", "hovernext_class",
    "he_x_raw", "he_y_raw",
    "warped_x_workpx", "warped_y_workpx",
    "labVal", "fov", "cell_local", "cosmx_cell_local", "cell_ID",
    "predicted_celltype", "sample",
    # CosMx metadata
    "x_slide_mm", "y_slide_mm", "Area.um2", "nCount_RNA", "nFeature_RNA",
    # Xenium metadata
    "x_centroid", "y_centroid", "cell_area", "nucleus_area",
    "transcript_counts", "total_counts", "control_probe_counts",
    "segmentation_method",
]


def build_final_dataframe(
    master: pd.DataFrame, columns: Optional[List[str]] = None
) -> pd.DataFrame:
    """Select and order the final output columns (those that exist)."""
    columns = columns or DEFAULT_FINAL_COLUMNS
    ordered = [c for c in columns if c in master.columns]
    return master[ordered].copy()

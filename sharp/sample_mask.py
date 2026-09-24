"""Per-sample masking of stitched CosMx imagery.

A CosMx slide commonly carries two samples imaged in one acquisition. Within a
single slide every FOV belongs to exactly one sample, so a sample can be
isolated by keeping only its FOVs' pixels in the stitched DNA and labels.

This is what lets the pipeline run *per sample* even when both samples live in
one stitched zarr, and it fixes the partial-H&E-coverage failure mode: each
sample is registered against only its own region, so an H&E that covers one
sample (or part of one) is aligned to the matching CosMx tissue instead of being
dragged across the whole slide.

The sample -> FOV mapping comes from the pooled metadata, scoped to one slide
via its ``Run_Tissue_name`` (FOV numbers repeat across slides, so the slide
scope is required).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .pairing import unpair_szudzik


def _norm(s: str) -> str:
    """Separator/zero-insensitive normalization (same rule as batch matching)."""
    parts = re.findall(r"[A-Za-z]+|\d+", str(s))
    return "".join(str(int(p)) if p.isdigit() else p.lower() for p in parts)


def resolve_slide_tissue_name(
    meta,
    sample_token: str,
    slide_col: str = "Run_Tissue_name",
    sample_col: str = "sample",
) -> Optional[str]:
    """Find the ``Run_Tissue_name`` whose sample set contains ``sample_token``.

    Matching is separator/zero-insensitive. Returns the matching slide name, or
    None if not found / ambiguous (caller can then fall back or error).
    """
    if slide_col not in meta.columns or sample_col not in meta.columns:
        return None
    target = _norm(sample_token)
    hits = []
    for slide, sub in meta.groupby(slide_col):
        norm_samples = {_norm(s) for s in sub[sample_col].unique()}
        if target in norm_samples:
            hits.append(slide)
    if len(hits) == 1:
        return hits[0]
    return None  # 0 or >1 -> ambiguous


def fovs_for_sample(
    meta,
    sample_token: str,
    slide_tissue_name: Optional[str] = None,
    slide_col: str = "Run_Tissue_name",
    sample_col: str = "sample",
    fov_col: str = "fov",
) -> List[int]:
    """Return the sorted FOV numbers belonging to ``sample_token`` on its slide.

    If ``slide_tissue_name`` is given the metadata is first restricted to that
    slide (required when FOV numbers repeat across slides). Matching on the
    sample value is separator/zero-insensitive.
    """
    df = meta
    if slide_tissue_name is not None and slide_col in meta.columns:
        df = meta[meta[slide_col] == slide_tissue_name]
    target = _norm(sample_token)
    mask = df[sample_col].astype(str).map(_norm) == target
    fovs = sorted(int(f) for f in df.loc[mask, fov_col].dropna().unique())
    return fovs


@dataclass
class SampleMask:
    """Result of masking stitched imagery to one sample."""

    dna: np.ndarray
    labels: np.ndarray
    fovs: List[int]
    bbox: Optional[Tuple[int, int, int, int]]  # (row0, row1, col0, col1) or None
    n_cells_kept: int


def mask_cosmx_to_fovs(
    dna: np.ndarray,
    labels: np.ndarray,
    fovs: Sequence[int],
    crop_to_bbox: bool = True,
    margin: int = 32,
) -> SampleMask:
    """Keep only pixels whose decoded FOV is in ``fovs``; zero the rest.

    ``labels`` are Szudzik-paired ``(fov, cell)``. We decode each nonzero label
    to its FOV and keep those in the wanted set; DNA is masked to the same
    footprint. With ``crop_to_bbox`` the outputs are cropped to the bounding box
    of the kept region (plus ``margin`` px), which removes the large empty area
    that otherwise pulls registration off course.
    """
    fov_set = set(int(f) for f in fovs)
    keep = np.zeros(labels.shape, dtype=bool)

    nz = labels > 0
    if nz.any():
        nz_vals = labels[nz]
        fov_of = unpair_szudzik(nz_vals)[0]
        in_sample = np.isin(fov_of, list(fov_set))
        keep_flat = np.zeros(nz_vals.shape, dtype=bool)
        keep_flat[in_sample] = True
        keep[nz] = keep_flat

    labels_m = np.where(keep, labels, 0).astype(labels.dtype)
    dna_m = np.where(keep, dna, 0).astype(dna.dtype)
    n_cells = int(np.unique(labels_m[labels_m > 0]).size)

    bbox = None
    if crop_to_bbox and keep.any():
        rows = np.where(keep.any(axis=1))[0]
        cols = np.where(keep.any(axis=0))[0]
        r0 = max(int(rows[0]) - margin, 0)
        r1 = min(int(rows[-1]) + 1 + margin, keep.shape[0])
        c0 = max(int(cols[0]) - margin, 0)
        c1 = min(int(cols[-1]) + 1 + margin, keep.shape[1])
        bbox = (r0, r1, c0, c1)
        dna_m = dna_m[r0:r1, c0:c1]
        labels_m = labels_m[r0:r1, c0:c1]

    return SampleMask(
        dna=dna_m, labels=labels_m, fovs=sorted(fov_set),
        bbox=bbox, n_cells_kept=n_cells,
    )


def drop_fovs_from_cosmx(
    dna: np.ndarray,
    labels: np.ndarray,
    drop_fovs: Sequence[int],
) -> SampleMask:
    """Zero out pixels whose decoded FOV is in ``drop_fovs``; keep the rest.

    The inverse of :func:`mask_cosmx_to_fovs`. Use when the CosMx DNA contains
    tissue that is MISSING from the paired H&E (e.g. a chunk torn off the slide
    before H&E scanning): removing those FOVs from the DNA makes the two images
    share the same footprint, so the rigid stage's translation seed lines up.

    Never crops -- the full frame is preserved so the label/nuclei coordinate
    frame stays consistent with the H&E.
    """
    drop_set = set(int(f) for f in drop_fovs)
    if not drop_set:
        return SampleMask(dna=dna, labels=labels, fovs=[], bbox=None,
                          n_cells_kept=int(np.unique(labels[labels > 0]).size))

    drop = np.zeros(labels.shape, dtype=bool)
    nz = labels > 0
    if nz.any():
        nz_vals = labels[nz]
        fov_of = unpair_szudzik(nz_vals)[0]
        in_drop = np.isin(fov_of, list(drop_set))
        drop_flat = np.zeros(nz_vals.shape, dtype=bool)
        drop_flat[in_drop] = True
        drop[nz] = drop_flat

    labels_m = np.where(drop, 0, labels).astype(labels.dtype)
    dna_m = np.where(drop, 0, dna).astype(dna.dtype)
    n_cells = int(np.unique(labels_m[labels_m > 0]).size)
    return SampleMask(dna=dna_m, labels=labels_m, fovs=sorted(drop_set),
                      bbox=None, n_cells_kept=n_cells)


def he_coverage_ratio(dna: np.ndarray, hematoxylin: np.ndarray,
                      thresh: float = 0.1) -> float:
    """Rough tissue-area ratio of H&E to DNA (foreground fraction comparison).

    Returns ``he_tissue_area / dna_tissue_area`` after thresholding each to
    foreground. A value well below ~0.6 suggests the H&E covers only part of the
    (masked) CosMx region -- a partial-coverage warning sign. This is a coarse
    heuristic, not a guarantee.
    """
    dna_area = float((dna > thresh).sum())
    he_area = float((hematoxylin > thresh).sum())
    if dna_area <= 0:
        return 0.0
    return he_area / dna_area

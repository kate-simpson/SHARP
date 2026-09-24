"""Quantify *registration* quality: how well the warped H&E overlays the nuclear stain.

This is deliberately separate from cell matching. The match rate mixes
registration accuracy with how many nuclei the detector found, so it is a poor
proxy for "is the alignment good". The metrics here look only at the two
aligned images and need no segmentation, so they also run on registration-only
outputs.

* **Foreground overlap** (Dice / IoU of the two tissue masks). Meaningful only
  when the instrument imaged the whole section: the masks should then
  coincide, and a shortfall reflects misalignment. Where only part of the
  section was profiled, Dice is bounded by the coverage fraction however good
  the registration, and restricting the H&E to the capture footprint does not
  rescue it -- the footprint comes from the nuclear stain's own mask, so the
  restricted comparison is close to tautological.

* **Mutual information** on the overlap (bits), and its normalized form. The
  standard cross-modality criterion, since nuclei are bright in the nuclear
  stain and dark in H&E. It has no absolute scale: it ranks stages within one
  image pair (rigid below affine in a correct run) and supports no threshold
  across samples.

* **Edge correlation** of Gaussian gradient magnitudes. Reported for
  completeness, not an acceptance criterion: the tissue outline is where the
  section folds and detaches between the assay and the H&E, and it says
  nothing about nucleus-level alignment.

None of these replaces inspecting ``qc_random_patches.pdf``: a slide-level
score can look healthy while a compartment sits misaligned.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np


# --------------------------------------------------------------------------- #
# tissue masks
# --------------------------------------------------------------------------- #
def tissue_mask(img: np.ndarray, method: str = "otsu", min_frac: float = 0.002) -> np.ndarray:
    """Boolean tissue mask for a single-channel, [0, 1]-ish image.

    ``method='otsu'`` thresholds at the Otsu level; ``'triangle'`` suits the
    heavy background skew typical of DAPI. Tiny objects below ``min_frac`` of
    the frame are removed so speckle does not inflate overlap.
    """
    from skimage.filters import threshold_otsu, threshold_triangle
    from ._compat import remove_objects_smaller_than

    a = np.asarray(img, dtype=np.float32)
    finite = a[np.isfinite(a)]
    if finite.size == 0 or finite.max() <= finite.min():
        return np.zeros(a.shape, dtype=bool)

    try:
        thr = threshold_triangle(finite) if method == "triangle" else threshold_otsu(finite)
    except Exception:
        thr = float(np.median(finite))

    mask = a > thr
    # Polarity guard. Tissue should be the MINORITY of the frame; if "above
    # threshold" selected most of the image, this image has dark tissue on a
    # bright background (e.g. inverted hematoxylin), so foreground is the other
    # side of the threshold. Without this, a cross-modality overlay can compare
    # one image's tissue against the other's background and score ~0.
    if mask.mean() > 0.5:
        mask = a < thr
    min_size = max(int(min_frac * mask.size), 1)
    return remove_objects_smaller_than(mask, min_size)


# --------------------------------------------------------------------------- #
# overlap metrics
# --------------------------------------------------------------------------- #
def dice_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> Dict[str, float]:
    """Dice and IoU between two boolean masks, plus their area ratio."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    inter = int(np.logical_and(a, b).sum())
    sa, sb = int(a.sum()), int(b.sum())
    union = sa + sb - inter
    dice = (2 * inter / (sa + sb)) if (sa + sb) else float("nan")
    iou = (inter / union) if union else float("nan")
    area_ratio = (min(sa, sb) / max(sa, sb)) if max(sa, sb) else float("nan")
    return {"dice": round(dice, 4), "iou": round(iou, 4),
            "area_ratio": round(area_ratio, 4),
            "area_fixed_px": sb, "area_moving_px": sa}


# --------------------------------------------------------------------------- #
# intensity agreement
# --------------------------------------------------------------------------- #
def mutual_information(
    fixed: np.ndarray, moving: np.ndarray, mask: Optional[np.ndarray] = None, bins: int = 64
) -> float:
    """Mutual information (bits) between two images over ``mask`` (or all px).

    The cross-modality criterion: high when knowing DAPI intensity predicts
    hematoxylin intensity, regardless of the -- possibly inverted -- mapping.
    Restricting to the tissue mask stops the shared background from dominating.
    """
    f = np.asarray(fixed, dtype=np.float32)
    m = np.asarray(moving, dtype=np.float32)
    if mask is not None:
        sel = np.asarray(mask, dtype=bool)
        f, m = f[sel], m[sel]
    else:
        f, m = f.ravel(), m.ravel()
    ok = np.isfinite(f) & np.isfinite(m)
    f, m = f[ok], m[ok]
    if f.size < 16:
        return float("nan")

    hist, _, _ = np.histogram2d(f, m, bins=bins)
    pxy = hist / hist.sum()
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    nz = pxy > 0
    mi = float((pxy[nz] * np.log2(pxy[nz] / (px[:, None] * py[None, :])[nz])).sum())
    return round(mi, 4)


def normalized_mutual_information(
    fixed: np.ndarray, moving: np.ndarray, mask: Optional[np.ndarray] = None, bins: int = 64
) -> float:
    """MI normalized by the mean marginal entropy, giving a ~[0, 1] scale.

    Less sensitive than raw MI to how much tissue is present, so it is a bit
    more comparable across images -- though still best read within a pair.
    """
    f = np.asarray(fixed, dtype=np.float32)
    m = np.asarray(moving, dtype=np.float32)
    if mask is not None:
        sel = np.asarray(mask, dtype=bool)
        f, m = f[sel], m[sel]
    else:
        f, m = f.ravel(), m.ravel()
    ok = np.isfinite(f) & np.isfinite(m)
    f, m = f[ok], m[ok]
    if f.size < 16:
        return float("nan")

    hist, _, _ = np.histogram2d(f, m, bins=bins)
    pxy = hist / hist.sum()
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)

    def _H(p):
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())

    hx, hy = _H(px), _H(py)
    nz = pxy > 0
    mi = float((pxy[nz] * np.log2(pxy[nz] / (px[:, None] * py[None, :])[nz])).sum())
    denom = 0.5 * (hx + hy)
    return round(mi / denom, 4) if denom > 0 else float("nan")


def edge_correlation(
    fixed: np.ndarray, moving: np.ndarray, mask: Optional[np.ndarray] = None, sigma: float = 2.0
) -> float:
    """Pearson correlation of gradient-magnitude (edge) maps over ``mask``.

    Structural rather than intensity agreement: do tissue boundaries coincide?
    Because it compares edge strength, not raw brightness, it sidesteps the
    modality inversion that defeats intensity correlation.
    """
    from scipy.ndimage import gaussian_gradient_magnitude

    ef = gaussian_gradient_magnitude(np.asarray(fixed, dtype=np.float32), sigma=sigma)
    em = gaussian_gradient_magnitude(np.asarray(moving, dtype=np.float32), sigma=sigma)
    if mask is not None:
        sel = np.asarray(mask, dtype=bool)
        ef, em = ef[sel], em[sel]
    else:
        ef, em = ef.ravel(), em.ravel()
    ok = np.isfinite(ef) & np.isfinite(em)
    ef, em = ef[ok], em[ok]
    if ef.size < 16 or ef.std() == 0 or em.std() == 0:
        return float("nan")
    return round(float(np.corrcoef(ef, em)[0, 1]), 4)


# --------------------------------------------------------------------------- #
# one-call scoring
# --------------------------------------------------------------------------- #
@dataclass
class AlignmentScore:
    dice: Optional[float]      # None when not reported (see score_alignment)
    iou: Optional[float]
    area_ratio: float
    mutual_information: float
    nmi: float
    edge_correlation: float
    overlap_frac: float          # fraction of the frame where both are tissue
    area_fixed_px: int
    area_moving_px: int

    def to_dict(self) -> Dict:
        return asdict(self)


def score_alignment(
    fixed: np.ndarray,
    moving_warped: np.ndarray,
    fixed_method: str = "triangle",
    moving_method: str = "otsu",
    bins: int = 64,
    report_dice: bool = True,
) -> AlignmentScore:
    """Score how well ``moving_warped`` overlays ``fixed`` in the same frame.

    Parameters
    ----------
    fixed:
        The reference image -- Xenium DAPI at working resolution
        (``artifacts.dna_work``).
    moving_warped:
        The warped hematoxylin in the SAME frame
        (``artifacts.registration.warped['syn']``).
    fixed_method, moving_method:
        Thresholding for each tissue mask. DAPI's skewed background suits
        'triangle'; hematoxylin suits Otsu.
    report_dice:
        Set False where the instrument imaged only part of the section, or the
        H&E carries tissue the run never covered. Dice and IoU are then bounded
        by the coverage fraction however good the registration, so a low value
        says nothing about alignment and reads as alarming. They come back as
        ``None``; mutual information and edge correlation are unaffected, and
        the tissue areas are still reported.

    Notes
    -----
    Both inputs must already be on the same grid -- which the pipeline
    guarantees, since the warped image is produced in the fixed frame. Passing
    unregistered images, or images of different shapes, is meaningless here.
    """
    fixed = np.asarray(fixed, dtype=np.float32)
    moving_warped = np.asarray(moving_warped, dtype=np.float32)
    if fixed.shape != moving_warped.shape:
        raise ValueError(
            f"fixed {fixed.shape} and moving {moving_warped.shape} must share a "
            "frame; pass the warped image, which lives in the fixed frame."
        )

    m_fixed = tissue_mask(fixed, method=fixed_method)
    m_moving = tissue_mask(moving_warped, method=moving_method)
    both = np.logical_and(m_fixed, m_moving)

    di = dice_iou(m_moving, m_fixed)
    return AlignmentScore(
        dice=di["dice"] if report_dice else None,
        iou=di["iou"] if report_dice else None,
        area_ratio=di["area_ratio"],
        mutual_information=mutual_information(fixed, moving_warped, mask=both, bins=bins),
        nmi=normalized_mutual_information(fixed, moving_warped, mask=both, bins=bins),
        edge_correlation=edge_correlation(fixed, moving_warped, mask=both),
        overlap_frac=round(float(both.sum()) / both.size, 4),
        area_fixed_px=di["area_fixed_px"],
        area_moving_px=di["area_moving_px"],
    )


def score_artifacts(artifacts, stage: str = "syn") -> AlignmentScore:
    """Score a completed pipeline run straight from its artifacts.

    Uses ``artifacts.dna_work`` as fixed and the warped hematoxylin at ``stage``
    ('syn' or 'rigid' or 'affine') as moving. Runs on registration-only
    outputs -- no segmentation required.
    """
    reg = artifacts.registration
    warped = getattr(reg, "warped", None) or {}
    if stage not in warped:
        raise ValueError(
            f"stage {stage!r} not available; run kept: {sorted(warped)}. "
            "Re-run with return_warped, or pick an available stage."
        )
    return score_alignment(artifacts.dna_work, warped[stage])




# --------------------------------------------------------------------------- #
# capture footprint (Xenium covers only part of the H&E)
# --------------------------------------------------------------------------- #
def _dilate_with_disk(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact binary dilation by ``skimage.morphology.disk(radius)``.

    A disk is a stack of horizontal segments, so the dilation is the OR, over
    the disk's rows, of a 1-D maximum filter with that row's half-width,
    shifted vertically by the row's offset. The cost is one linear pass per
    distinct half-width, with byte-sized temporaries, instead of one visit per
    footprint pixel. Pixels beyond the border count as background, which gives
    the same result as scikit-image for dilation and, applied to the
    complement, for erosion: no padding brings an outside pixel closer to an
    interior one than the edge pixel it would copy.
    """
    from scipy.ndimage import maximum_filter1d
    from skimage.morphology import disk

    half = (disk(radius).astype(bool).sum(axis=1) - 1) // 2
    H, W = mask.shape
    padded = np.pad(np.asarray(mask, dtype=bool), radius).view(np.uint8)
    out = np.zeros((H, W), dtype=bool)
    for w in np.unique(half):
        rows = maximum_filter1d(padded, size=2 * int(w) + 1, axis=1).view(bool)
        for i in np.flatnonzero(half == w):
            out |= rows[i:i + H, radius:radius + W]
    return out


def _close_with_disk(mask: np.ndarray, radius: int) -> np.ndarray:
    """``skimage.morphology.closing(mask, disk(radius))``, computed fast.

    Identical result (see the test suite), from two exact shortcuts: the disk
    is applied as stacked 1-D filters (:func:`_dilate_with_disk`), and the work
    is confined to the foreground's bounding box plus a margin of two radii --
    the dilation reaches one radius beyond the foreground and the erosion
    looks one radius further, so nothing outside that window can become True
    or influence a pixel that does.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return np.zeros_like(mask, dtype=bool)
    cols = np.flatnonzero(mask.any(axis=0))
    pad = 2 * radius + 1
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, mask.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, mask.shape[1])
    dilated = _dilate_with_disk(mask[r0:r1, c0:c1], radius)
    out = np.zeros_like(mask, dtype=bool)
    out[r0:r1, c0:c1] = ~_dilate_with_disk(~dilated, radius)
    return out


def capture_footprint(
    dapi: np.ndarray,
    close_radius: int = 15,
    fill: bool = True,
    dilate: int = 0,
) -> np.ndarray:
    """Boolean mask of the region the spatial platform actually captured.

    The nuclear-stain image only exists where the instrument imaged, so its
    tissue footprint IS the capture area. H&E nuclei outside it have no
    spatial-transcriptomics counterpart and cannot match anything, which is why
    the matching rates use it as their denominator
    (:func:`sharp.matching_qc.match_metrics_in_footprint`).

    The raw DAPI tissue mask is holey (gaps between nuclei), so it is
    morphologically closed and hole-filled into a solid region. ``dilate``
    grows it slightly to tolerate a soft capture boundary.

    Returns a mask in the same frame as ``dapi`` -- i.e. the common working
    canvas, so it applies directly to the warped H&E.
    """
    from scipy import ndimage as ndi

    m = tissue_mask(dapi, method="triangle")
    if close_radius > 0:
        m = _close_with_disk(m, int(close_radius))
    if fill:
        m = ndi.binary_fill_holes(m)
    if dilate > 0:
        m = ndi.binary_dilation(m, iterations=dilate)
    return m


def footprint_bounds(footprint: np.ndarray, pad: int = 0) -> Optional[tuple]:
    """Bounding box ``(r0, r1, c0, c1)`` of a footprint mask, optionally padded.

    The smallest axis-aligned rectangle containing the mask, in the mask's
    own frame. Not ``he_crop`` bounds by itself when the mask comes from the
    nuclear stain: ``he_crop`` is in the H&E's frame, so use
    :func:`he_crop_bounds_from_run`. Returns ``None`` if the mask is empty.
    """
    ys, xs = np.where(footprint)
    if ys.size == 0:
        return None
    r0, r1 = int(ys.min()), int(ys.max()) + 1
    c0, c1 = int(xs.min()), int(xs.max()) + 1
    if pad:
        H, W = footprint.shape
        r0, c0 = max(0, r0 - pad), max(0, c0 - pad)
        r1, c1 = min(H, r1 + pad), min(W, c1 + pad)
    return (r0, r1, c0, c1)



# --------------------------------------------------------------------------- #
# scoring already-completed runs, from disk
# --------------------------------------------------------------------------- #
def score_from_overlay_tiff(overlay_path) -> Optional["AlignmentScore"]:
    """Score a completed run from its ``overlay_*.tif`` QC image.

    ``save_three_channel_tiff`` writes R = warped hematoxylin and B = nuclear
    stain, both in the fixed frame -- everything :func:`score_alignment` needs,
    already on disk -- so a finished run can be scored without reloading the
    platform data or re-applying any transform. The tissue masks are the ones
    the pipeline uses for ``alignment_quality.json``; scores differ from it only
    by the 8-bit quantization of the TIFF. Returns ``None`` if the file is
    missing or unreadable.
    """
    import tifffile
    from pathlib import Path

    overlay_path = Path(overlay_path)
    if not overlay_path.exists():
        return None
    try:
        rgb = tifffile.imread(overlay_path)
    except Exception:
        return None
    if rgb.ndim != 3 or rgb.shape[-1] < 3:
        return None
    hema = rgb[..., 0].astype(np.float32) / 255.0    # R = warped hematoxylin
    dapi = rgb[..., 2].astype(np.float32) / 255.0    # B = nuclear stain (fixed)
    return score_alignment(dapi, hema)

def he_crop_bounds_from_run(artifacts, pad_frac: float = 0.05) -> Optional[tuple]:
    """Suggest ``he_crop`` bounds from a completed run, as ``(r0, r1, c0, c1)``.

    ``he_crop`` crops the oriented H&E at working resolution, in the H&E's own
    frame, before registration. The captured region is known only in the
    nuclear stain's (fixed) frame, so its footprint is carried into the H&E's
    frame through the inverse of the run's affine transform, and the bounding
    box of the result is padded by ``pad_frac`` of its size. If the run itself
    was cropped, its crop origin is added back, so the bounds always refer to
    the uncropped H&E and go straight into ``RegistrationConfig(he_crop=...)``.

    Re-running with them restricts registration to the captured region, so
    un-imaged H&E tissue no longer pulls the alignment. Returns ``None`` if no
    footprint is found.
    """
    from .registration import _require_ants, to_ants

    _require_ants()
    import ants

    fp = capture_footprint(artifacts.dna_work)
    if footprint_bounds(fp) is None:
        return None
    reg = artifacts.registration
    tl = list(getattr(reg, "affine_fwd", None) or getattr(reg, "rigid_fwd", None) or [])
    if not tl:
        raise ValueError(
            "he_crop_bounds_from_run needs a run with saved rigid or affine transforms"
        )
    mpp = float(artifacts.config.work_mpp)
    # fixed-frame mask -> H&E frame: the inverse of the forward (moving ->
    # fixed) transforms, applied in reverse order
    in_he = ants.apply_transforms(
        fixed=to_ants(artifacts.h_work, mpp),
        moving=to_ants(fp.astype(np.float32), mpp),
        transformlist=tl[::-1],
        whichtoinvert=[True] * len(tl),
        interpolator="nearestNeighbor",
    ).numpy() > 0.5
    box = footprint_bounds(in_he)
    if box is None:
        return None
    r0, r1, c0, c1 = box
    pad_r, pad_c = int(pad_frac * (r1 - r0)), int(pad_frac * (c1 - c0))
    # the real H&E occupies the top-left of the padded canvas
    Hh, Wh = artifacts.he.hematoxylin.shape[:2]
    r0, r1 = max(0, r0 - pad_r), min(Hh, r1 + pad_r)
    c0, c1 = max(0, c0 - pad_c), min(Wh, c1 + pad_c)
    prev = getattr(artifacts.config, "he_crop", None)
    if prev is not None:
        pr, pc = int(prev[0]), int(prev[2])
        r0, r1, c0, c1 = r0 + pr, r1 + pr, c0 + pc, c1 + pc
    return (int(r0), int(r1), int(c0), int(c1))
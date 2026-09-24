"""ANTs-based registration of hematoxylin (moving) onto the platform's nuclear stain (fixed)."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ._compat import fill_holes_smaller_than, remove_objects_smaller_than

try:
    import ants
except ImportError:  # pragma: no cover - ants is an optional heavy dependency
    ants = None


def _require_ants():
    if ants is None:
        raise ImportError(
            "antspyx is required for registration. Install with `pip install antspyx`."
        )


@dataclass
class RegistrationResult:
    """Forward/inverse transform paths for each registration stage.

    The ``warped_hematoxylin`` arrays from each stage are optional and only
    populated when ``return_warped=True`` is passed to :func:`register`.
    """

    rigid_fwd: List[str]
    rigid_inv: List[str]
    affine_fwd: List[str]
    affine_inv: List[str]
    syn_fwd: List[str]
    syn_inv: List[str]
    warped: Dict[str, np.ndarray] = field(default_factory=dict)
    # (dy, dx) translation, in working pixels, that seeded the rigid stage.
    # Informational only: the seed is composed into the rigid forward transform,
    # so every later stage and the centroid warp already include it. Shifting
    # centroids by it as well would apply it twice -- a uniform whole-slide
    # offset that looks like a registration error.
    seed_shift: tuple = (0.0, 0.0)

    @property
    def fwdtransforms(self) -> List[str]:
        """Forward transform list for the full (SyN) registration."""
        return self.syn_fwd

    @property
    def invtransforms(self) -> List[str]:
        return self.syn_inv


def to_ants(img: np.ndarray, work_mpp: float):
    """Wrap a 2-D numpy array as an ANTs image with isotropic ``work_mpp`` spacing."""
    _require_ants()
    return ants.from_numpy(img.astype(np.float32), spacing=(work_mpp, work_mpp))


def tissue_mask(
    img: np.ndarray,
    *,
    percentile: float = 25.0,
    min_object_frac: float = 0.0005,
    closing_radius: int = 3,
) -> np.ndarray:
    """Binary foreground (tissue) mask for a single-channel image.

    Used to constrain registration to real tissue so background stain and
    empty scan area don't pull the alignment. Threshold is a low percentile of
    the *non-zero* intensities (robust to a faint background haze), followed by
    morphological closing and small-object removal.

    Returns a uint8 array (1 = tissue, 0 = background), same shape as ``img``.
    """
    from skimage import morphology
    from skimage.filters import threshold_otsu

    a = img.astype(np.float32)
    nz = a[a > 0]
    if nz.size == 0:
        return np.zeros(a.shape, dtype=np.uint8)

    # Otsu on the non-zero intensities; fall back to a percentile if Otsu is
    # degenerate (very faint or near-constant foreground).
    try:
        t = float(threshold_otsu(nz))
    except Exception:
        t = float(np.percentile(nz, percentile))
    # Guard against an Otsu threshold that keeps almost everything (faint
    # background stain): never go below the requested percentile of non-zero.
    t = max(t, float(np.percentile(nz, percentile)))

    mask = a > t
    if closing_radius > 0:
        mask = morphology.closing(mask, morphology.disk(closing_radius))
    min_size = int(min_object_frac * mask.size)
    if min_size > 0:
        mask = remove_objects_smaller_than(mask, min_size)
        mask = fill_holes_smaller_than(mask, min_size)
    return mask.astype(np.uint8)


def translation_seed_from_masks(
    fixed_mask: np.ndarray,
    moving_mask: np.ndarray,
    *,
    max_downsample: int = 2048,
    refine: bool = True,
) -> tuple[float, float]:
    """Best translation-only shift to overlap two binary tissue masks.

    Finds the (row, col) shift that, applied to ``moving_mask``, maximizes its
    foreground overlap with ``fixed_mask``, via FFT cross-correlation. This is
    translation-only by construction (no rotation) and needs no blob pairing --
    with multiple disconnected tissue masses whose relative spacing is preserved
    between modalities, the best global shift lines all of them up at once.

    A coarse shift is found on downsampled masks (fast), then -- when
    ``refine`` is set -- refined at FULL resolution with a local search around
    the coarse estimate, so the result is accurate to ~1 px rather than
    quantized to the downsample step. The coarse quantization (which on a large
    slide can be ~10-20 px, i.e. a cell-width or two) is exactly what leaves a
    small consistent residual offset after rigid; the refinement removes it.

    Returns ``(dy, dx)`` in full-resolution pixels: how far to move the moving
    image so its tissue lands on the fixed tissue.
    """
    from scipy.signal import fftconvolve

    fm = fixed_mask.astype(np.float32)
    mm = moving_mask.astype(np.float32)

    # ----- coarse shift on downsampled masks -----
    H = max(fm.shape[0], mm.shape[0])
    W = max(fm.shape[1], mm.shape[1])
    step = max(1, int(np.ceil(max(H, W) / max_downsample)))
    fs = fm[::step, ::step]
    ms = mm[::step, ::step]

    corr = fftconvolve(fs, ms[::-1, ::-1], mode="full")
    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = (peak[0] - (ms.shape[0] - 1)) * step
    dx = (peak[1] - (ms.shape[1] - 1)) * step

    if not refine or step == 1:
        return float(dy), float(dx)

    # ----- full-resolution local refinement around the coarse shift -----
    # Search a small window at full resolution by scoring actual foreground
    # overlap. Operate on a crop around the union tissue bbox (with margin), and
    # compute overlap by integer-shifted array slicing (no per-trial allocation),
    # so the local search is fast even on a very large canvas.
    fmb = fm > 0.5
    mmb = mm > 0.5
    ys, xs = np.where(fmb | mmb)
    if ys.size == 0:
        return float(dy), float(dx)
    margin = int(step) + 4
    r0 = max(0, ys.min() - margin); r1 = min(fmb.shape[0], ys.max() + margin + 1)
    c0 = max(0, xs.min() - margin); c1 = min(fmb.shape[1], xs.max() + margin + 1)
    A = fmb[r0:r1, c0:c1]          # fixed crop
    B = mmb[r0:r1, c0:c1]          # moving crop
    Hc, Wc = A.shape

    def _overlap(ty: int, tx: int) -> int:
        # count overlap of A with B shifted by (ty, tx), via slice intersection
        ay0 = max(0, ty); ay1 = min(Hc, Hc + ty)
        by0 = max(0, -ty); by1 = min(Hc, Hc - ty)
        ax0 = max(0, tx); ax1 = min(Wc, Wc + tx)
        bx0 = max(0, -tx); bx1 = min(Wc, Wc - tx)
        if ay1 <= ay0 or ax1 <= ax0:
            return 0
        return int(np.count_nonzero(
            A[ay0:ay1, ax0:ax1] & B[by0:by1, bx0:bx1]
        ))

    best = (int(dy), int(dx))
    best_overlap = -1
    search = int(step) + 2
    for coarse_local in (max(1, search // 3), 1):
        cy, cx = best
        found = best
        for ddy in range(-search, search + 1, coarse_local):
            for ddx in range(-search, search + 1, coarse_local):
                ov = _overlap(cy + ddy, cx + ddx)
                if ov > best_overlap:
                    best_overlap = ov
                    found = (cy + ddy, cx + ddx)
        best = found
        search = coarse_local

    return float(best[0]), float(best[1])


# --------------------------------------------------------------------------- #
# resource estimation
# --------------------------------------------------------------------------- #
#: Rough per-pixel cost of SyN with a CC metric, in bytes. The displacement
#: field is 2 x float32 = 8 B/px on its own; ANTs also holds the gradient
#: field, the moving/fixed pyramids and several working buffers, which in
#: practice lands around 4-5x that. Deliberately an over-estimate: predicting
#: a failure that does not happen costs a warning, missing one costs an hour.
SYN_BYTES_PER_PIXEL = 40


def estimate_syn_memory_gb(canvas_shape) -> float:
    """Approximate peak RAM for SyN over a canvas of this size, in GB."""
    h, w = canvas_shape[0], canvas_shape[1]
    return h * w * SYN_BYTES_PER_PIXEL / 1e9


def recommend_work_mpp(canvas_shape, work_mpp: float, budget_gb: float = 12.0) -> float:
    """Coarsest-to-finest work_mpp that should fit SyN inside ``budget_gb``.

    Memory scales with pixel count, so with the square of resolution: halving
    work_mpp quadruples the cost. Returned rounded up to something tidy.
    """
    need = estimate_syn_memory_gb(canvas_shape)
    if need <= budget_gb:
        return work_mpp
    factor = (need / budget_gb) ** 0.5
    scaled = work_mpp * factor
    for tidy in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0):
        if tidy >= scaled:
            return tidy
    return round(scaled, 1)


def register(
    dna: np.ndarray,
    hematoxylin: np.ndarray,
    work_mpp: float,
    *,
    rigid_iterations=(1000, 1000, 500, 250),
    rigid_smoothing_sigmas=(3, 2, 1, 0),
    rigid_shrink_factors=(8, 4, 2, 1),
    syn_metric: str = "CC",
    syn_sampling: int = 4,
    reg_iterations=(100, 100, 70, 50, 20),
    grad_step: float = 0.2,
    flow_sigma: float = 3,
    total_sigma: float = 0,
    use_tissue_mask: bool = False,
    dna_mask: Optional[np.ndarray] = None,
    hematoxylin_mask: Optional[np.ndarray] = None,
    initial_align: str = "com",
    affine_only: bool = False,
    return_warped: bool = False,
    on_stage=None,
    verbose: bool = False,
) -> RegistrationResult:
    """Run the Rigid -> Affine -> SyN cascade.

    ``fixed = dna``, ``moving = hematoxylin``. Each stage is initialized from
    the previous stage's forward transform.

    Mask-constrained registration (``use_tissue_mask=True``) restricts the
    similarity metric to real tissue on both images, so background hematoxylin
    stain (no DNA beneath it) and missing/extra tissue can't drag the alignment
    off. The fixed (DNA) mask and moving (H&E) mask are auto-computed via
    :func:`tissue_mask` unless ``dna_mask`` / ``hematoxylin_mask`` are supplied.

    ``initial_align`` seeds the rigid stage so it doesn't start from a large
    offset (the usual cause of "H&E flung to the side"):
      - ``"com"`` (default; ``"translation"`` is a synonym): a
        translation-only seed from the FFT cross-correlation of the two tissue
        masks, which finds the overlap even for several disconnected pieces
        far apart in the padded canvas. There is no rotation search, so the
        H&E orientation must already be right.
      - ``"identity"``: no seed.

    ``affine_only=True`` stops after the affine stage. The affine result then
    stands in for the "syn" stage -- ``syn_fwd`` / ``syn_inv`` are the affine
    transforms, ``warped["syn"]`` is the affine image, and ``on_stage`` is
    called for "syn" with it -- so callers need no special case. Not
    recommended: affine cannot correct local distortion, so some regions may
    remain unaligned.
    """
    _require_ants()
    fixed = to_ants(dna, work_mpp)
    moving = to_ants(hematoxylin, work_mpp)

    fixed_mask = moving_mask = None
    if use_tissue_mask:
        fm = dna_mask if dna_mask is not None else tissue_mask(dna)
        mm = hematoxylin_mask if hematoxylin_mask is not None else tissue_mask(hematoxylin)
        fixed_mask = to_ants(fm.astype(np.float32), work_mpp)
        moving_mask = to_ants(mm.astype(np.float32), work_mpp)

    # Seed the rigid stage with a translation that overlaps the tissues, found
    # by mask cross-correlation (translation-only; robust for multiple
    # disconnected tissue masses). We pass it as an ANTs initial_transform
    # rather than pre-shifting the image array: a large shift (often >10k px in
    # the padded canvas) would push tissue off the edge if applied to the array
    # (lossy), whereas an ANTs transform samples from the full original image
    # (no clipping). Because the seed is composed into rigid's forward
    # transform, every downstream stage and the centroid warp inherit it
    # automatically -- one source of truth, no separate point bookkeeping.
    seed_shift = (0.0, 0.0)
    rigid_init = None
    if initial_align in ("com", "com_translation", "translation"):
        try:
            fm_seed = (dna_mask if dna_mask is not None
                       else (fm if use_tissue_mask else tissue_mask(dna)))
            mm_seed = (hematoxylin_mask if hematoxylin_mask is not None
                       else (mm if use_tissue_mask else tissue_mask(hematoxylin)))
            dy, dx = translation_seed_from_masks(fm_seed, mm_seed)
            seed_shift = (dy, dx)
            if verbose:
                print(f"  translation seed (dy, dx) = ({dy:.0f}, {dx:.0f}) px")
            if dy != 0.0 or dx != 0.0:
                import tempfile

                # ITK translation convention for this antspyx build, determined
                # empirically: params=[a00,a01,a10,a11, p0, p1] where p0 controls
                # the ROW axis and p1 the COLUMN axis, and the warped output moves
                # by NEGATIVE the parameter (fixed->moving pull). To move the
                # moving tissue onto the fixed tissue by (dy, dx) in (row, col),
                # set p0 = -dy, p1 = -dx (in physical units).
                tx = ants.create_ants_transform(
                    transform_type="AffineTransform", dimension=2,
                    parameters=[1.0, 0.0, 0.0, 1.0,
                                -dy * work_mpp, -dx * work_mpp],
                    fixed_parameters=[0.0, 0.0],
                )
                _tmp = tempfile.NamedTemporaryFile(suffix=".mat", delete=False)
                _tmp.close()
                ants.write_transform(tx, _tmp.name)
                rigid_init = _tmp.name
        except Exception as e:
            if verbose:
                print(f"  translation seed failed ({e}); using identity init")
            seed_shift = (0.0, 0.0)
            rigid_init = None

    rigid = ants.registration(
        fixed=fixed, moving=moving, type_of_transform="Rigid",
        initial_transform=rigid_init,
        aff_metric="mattes",
        aff_iterations=rigid_iterations,
        aff_smoothing_sigmas=rigid_smoothing_sigmas,
        aff_shrink_factors=rigid_shrink_factors,
        mask=fixed_mask, moving_mask=moving_mask,
        verbose=verbose,
    )
    if on_stage is not None:
        try:
            on_stage("rigid", rigid["warpedmovout"].numpy())
        except Exception:
            pass
    affine = ants.registration(
        fixed=fixed, moving=moving, type_of_transform="Affine",
        initial_transform=rigid["fwdtransforms"][0],
        aff_metric="mattes",
        aff_iterations=rigid_iterations,
        aff_smoothing_sigmas=rigid_smoothing_sigmas,
        aff_shrink_factors=rigid_shrink_factors,
        mask=fixed_mask, moving_mask=moving_mask,
        verbose=verbose,
    )
    if on_stage is not None:
        try:
            on_stage("affine", affine["warpedmovout"].numpy())
        except Exception:
            pass
    if affine_only:
        # SyN disabled: the affine result stands in for the "syn" stage, so
        # its transforms are saved again under the syn names and everything
        # downstream runs unchanged.
        syn = affine
    else:
        try:
            syn = ants.registration(
                fixed=fixed, moving=moving, type_of_transform="SyNOnly",
                initial_transform=affine["fwdtransforms"][0],
                syn_metric=syn_metric, syn_sampling=syn_sampling,
                reg_iterations=reg_iterations,
                grad_step=grad_step, flow_sigma=flow_sigma, total_sigma=total_sigma,
                mask=fixed_mask, moving_mask=moving_mask,
                verbose=verbose,
            )
        except RuntimeError as e:
            # ANTs reports a dead antsRegistration process as a bare "error code 1"
            # with nothing on stderr. On a canvas this size that is nearly always
            # the OS killing it for memory, so say so rather than passing the
            # opaque code up after an hour of compute.
            shape = tuple(fixed.numpy().shape)
            mp = shape[0] * shape[1] / 1e6
            need = estimate_syn_memory_gb(shape)
            raise RuntimeError(
                f"SyN registration failed on a {shape[0]} x {shape[1]} canvas "
                f"({mp:.0f} MP, needing roughly {need:.0f} GB).\n"
                f"ANTs reports only '{e}'; at this size the cause is almost always "
                f"running out of memory.\n"
                f"Options, cheapest first:\n"
                f"  - raise work_mpp (memory scales with its square: 1.0 -> 2.0 "
                f"cuts this ~4x)\n"
                f"  - crop the H&E to the imaged region via he_crop, or "
                f"use_tissue_mask=True; most of a whole-slide canvas is empty "
                f"padding around a much smaller CosMx region\n"
                f"  - run with syn_metric='mattes', which is far lighter than CC"
            ) from e
    if on_stage is not None:
        try:
            on_stage("syn", syn["warpedmovout"].numpy())
        except Exception:
            pass

    result = RegistrationResult(
        rigid_fwd=list(rigid["fwdtransforms"]),
        rigid_inv=list(rigid["invtransforms"]),
        affine_fwd=list(affine["fwdtransforms"]),
        affine_inv=list(affine["invtransforms"]),
        syn_fwd=list(syn["fwdtransforms"]),
        syn_inv=list(syn["invtransforms"]),
        seed_shift=seed_shift,
    )
    if return_warped:
        result.warped = {
            "rigid": rigid["warpedmovout"].numpy(),
            "affine": affine["warpedmovout"].numpy(),
            "syn": syn["warpedmovout"].numpy(),
        }
    return result


def save_transforms(result: RegistrationResult, out_dir: Path) -> Dict[str, List[str]]:
    """Copy every transform file into ``out_dir/transforms`` and return the new
    paths grouped by stage. Suitable for embedding in a manifest.
    """
    transforms_dir = Path(out_dir) / "transforms"
    transforms_dir.mkdir(parents=True, exist_ok=True)

    groups = {
        "rigid_fwd": result.rigid_fwd, "rigid_inv": result.rigid_inv,
        "affine_fwd": result.affine_fwd, "affine_inv": result.affine_inv,
        "syn_fwd": result.syn_fwd, "syn_inv": result.syn_inv,
    }
    saved: Dict[str, List[str]] = {}
    for name, tlist in groups.items():
        out_paths = []
        for i, tp in enumerate(tlist):
            ext = ".nii.gz" if tp.endswith(".nii.gz") else Path(tp).suffix
            dst = transforms_dir / f"{name}_{i}{ext}"
            # When transforms were REUSED from a previous run, `tp` already IS
            # the destination, and shutil.copy raises SameFileError. Re-saving
            # is a no-op in that case, so skip it rather than fail the run.
            try:
                same = dst.exists() and os.path.samefile(tp, dst)
            except OSError:
                same = Path(tp).resolve() == dst.resolve()
            if not same:
                shutil.copy(tp, dst)
            out_paths.append(str(dst))
        saved[name] = out_paths
    return saved


def load_transforms(manifest_transforms: Dict[str, List[str]]) -> RegistrationResult:
    """Rebuild a :class:`RegistrationResult` from a manifest's transform dict."""
    return RegistrationResult(
        rigid_fwd=manifest_transforms.get("rigid_fwd", []),
        rigid_inv=manifest_transforms.get("rigid_inv", []),
        affine_fwd=manifest_transforms.get("affine_fwd", []),
        affine_inv=manifest_transforms.get("affine_inv", []),
        syn_fwd=manifest_transforms["syn_fwd"],
        syn_inv=manifest_transforms.get("syn_inv", []),
    )


def warp_image(
    moving_img: np.ndarray,
    fixed_img: np.ndarray,
    transformlist: List[str],
    work_mpp: float,
    interpolator: str = "linear",
) -> np.ndarray:
    """Apply ``transformlist`` to warp ``moving_img`` into ``fixed_img``'s frame."""
    _require_ants()
    fixed = to_ants(fixed_img, work_mpp)
    moving = to_ants(moving_img, work_mpp)
    return ants.apply_transforms(
        fixed=fixed, moving=moving,
        transformlist=transformlist, interpolator=interpolator,
    ).numpy()


def warp_rgb(
    moving_rgb: np.ndarray,
    fixed_img: np.ndarray,
    transformlist: List[str],
    work_mpp: float,
) -> np.ndarray:
    """Warp each channel of an RGB float image and clip to [0, 1]."""
    out = np.zeros_like(moving_rgb, dtype=np.float32)
    for ch in range(moving_rgb.shape[-1]):
        out[..., ch] = np.clip(
            warp_image(moving_rgb[..., ch], fixed_img, transformlist, work_mpp), 0, 1
        )
    return out

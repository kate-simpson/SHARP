"""Inline QC figures, ported from the original registration notebook.

Each function builds one matplotlib figure, optionally saves it to ``out_dir``,
and optionally calls ``plt.show()`` so it renders inline in Jupyter / VS Code.
They are deliberately side-effecting (that is the point — you watch the
registration work), but every function also returns its ``Figure`` so callers
can embed or further customize.

Heavy imports (matplotlib) are kept local to this module so the rest of the
package stays importable in headless contexts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

try:
    import matplotlib
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def _check_mpl():
    if plt is None:
        raise ImportError("matplotlib is required for QC plots. `pip install matplotlib`.")


def _finish(fig, out_path: Optional[Path], show: bool, dpi: int = 150):
    """Save (if path given) and show/close a figure."""
    if out_path is not None:
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _stretch(img, vmin, vmax):
    return np.clip((img - vmin) / max(vmax - vmin, 1e-8), 0, 1)


# --------------------------------------------------------------------------- #
# 1. orientation check: DNA vs oriented H&E
# --------------------------------------------------------------------------- #
def plot_orientation_check(
    dna: np.ndarray,
    he_rgb_oriented: np.ndarray,
    downsample: int = 4,
    out_path: Optional[Path] = None,
    show: bool = True,
):
    """Side-by-side of DNA (target orientation) and the oriented H&E RGB."""
    _check_mpl()
    ds = downsample
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    axes[0].imshow(dna[::ds, ::ds], cmap="gray", vmin=0, vmax=0.5)
    axes[0].set_title("CosMx DNA (target orientation)")
    axes[0].axis("off")
    axes[1].imshow(he_rgb_oriented[::ds, ::ds])
    axes[1].set_title("H&E oriented")
    axes[1].axis("off")
    fig.tight_layout()
    return _finish(fig, out_path, show)


# --------------------------------------------------------------------------- #
# 2. registration-stage overlay: DNA | warped hematoxylin | overlay
# --------------------------------------------------------------------------- #
def plot_registration_stage(
    dna: np.ndarray,
    warped_hematoxylin: np.ndarray,
    stage_name: str,
    downsample: int = 4,
    out_path: Optional[Path] = None,
    show: bool = True,
):
    """Three panels: DNA, warped hematoxylin, and a red/blue overlay.

    ``stage_name`` is e.g. 'RIGID', 'AFFINE', 'SYN'.
    """
    _check_mpl()
    ds = downsample
    d = dna[::ds, ::ds]
    h = warped_hematoxylin[::ds, ::ds]
    overlay = np.stack(
        [np.clip(h, 0, 1), np.zeros_like(d), np.clip(d, 0, 1)], axis=-1
    )
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    axes[0].imshow(d, cmap="gray", vmin=0, vmax=0.5)
    axes[0].set_title("DNA")
    axes[0].axis("off")
    axes[1].imshow(h, cmap="gray", vmin=0, vmax=0.5)
    axes[1].set_title(f"Hematoxylin after {stage_name}")
    axes[1].axis("off")
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay (red=H, blue=DNA)")
    axes[2].axis("off")
    fig.tight_layout()
    return _finish(fig, out_path, show)


# --------------------------------------------------------------------------- #
# 3. HN centroids scattered over the moving (hematoxylin) image
# --------------------------------------------------------------------------- #
def plot_centroids_over_tissue(
    hematoxylin: np.ndarray,
    hn_x_moving: np.ndarray,
    hn_y_moving: np.ndarray,
    downsample: int = 4,
    max_points: int = 5000,
    seed: int = 0,
    out_path: Optional[Path] = None,
    show: bool = True,
):
    """Scatter a random subset of HN centroids over the hematoxylin image.

    Points should land on tissue everywhere; large off-tissue clouds indicate a
    coordinate-orientation problem before registration.
    """
    _check_mpl()
    ds = downsample
    n = len(hn_x_moving)
    rng = np.random.default_rng(seed)
    sub = rng.choice(n, size=min(max_points, n), replace=False)
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(hematoxylin[::ds, ::ds], cmap="gray")
    ax.scatter(
        np.asarray(hn_x_moving)[sub] / ds,
        np.asarray(hn_y_moving)[sub] / ds,
        s=0.5, c="lime", alpha=0.4,
    )
    ax.set_title("HN centroids over hematoxylin — should land on tissue everywhere")
    ax.axis("off")
    return _finish(fig, out_path, show)


# --------------------------------------------------------------------------- #
# 4. per-FOV alignment panels (DNA | warped H | overlay with cell outlines)
# --------------------------------------------------------------------------- #
def plot_fov_panels(
    dna: np.ndarray,
    warped_hematoxylin: np.ndarray,
    labels: np.ndarray,
    fovs_to_show: Sequence[int],
    label_to_fov: Dict[int, int],
    half_window: int = 280,
    vmin_dna: float = 0.25,
    vmax_dna: float = 0.85,
    vmin_h: float = 0.25,
    vmax_h: float = 0.85,
    out_path: Optional[Path] = None,
    show: bool = True,
):
    """Zoomed per-FOV panels with cell outlines, for close visual inspection.

    ``label_to_fov`` maps each label value to its decoded FOV (build it once
    via :func:`build_label_to_fov`).
    """
    _check_mpl()
    from skimage.segmentation import find_boundaries

    rows = list(fovs_to_show)
    fig, axes = plt.subplots(len(rows), 3, figsize=(18, 6 * len(rows)))
    if len(rows) == 1:
        axes = axes[np.newaxis, :]

    for row_i, fov_num in enumerate(rows):
        fov_labels = np.array([lv for lv, fv in label_to_fov.items() if fv == fov_num])
        fov_mask = np.isin(labels, fov_labels) if len(fov_labels) else np.zeros_like(labels, bool)
        if not fov_mask.any():
            for col in range(3):
                axes[row_i, col].axis("off")
            axes[row_i, 0].set_title(f"FOV {fov_num} — not found")
            continue
        ys, xs = np.where(fov_mask)
        cy = (ys.min() + ys.max()) // 2
        cx = (xs.min() + xs.max()) // 2
        y0 = max(0, cy - half_window)
        x0 = max(0, cx - half_window)
        y1 = min(dna.shape[0], y0 + 2 * half_window)
        x1 = min(dna.shape[1], x0 + 2 * half_window)

        dna_crop = dna[y0:y1, x0:x1]
        h_crop = warped_hematoxylin[y0:y1, x0:x1]
        lbl_crop = labels[y0:y1, x0:x1]
        bnd = find_boundaries(lbl_crop, mode="outer")

        axes[row_i, 0].imshow(dna_crop, cmap="gray", vmin=vmin_dna, vmax=vmax_dna)
        axes[row_i, 0].set_title(f"FOV {fov_num} — DNA")
        axes[row_i, 0].axis("off")
        axes[row_i, 1].imshow(h_crop, cmap="gray", vmin=vmin_h, vmax=vmax_h)
        axes[row_i, 1].set_title(f"FOV {fov_num} — Warped hematoxylin")
        axes[row_i, 1].axis("off")
        rgb = np.stack(
            [
                _stretch(h_crop, vmin_h, vmax_h),
                bnd.astype(np.float32),
                _stretch(dna_crop, vmin_dna, vmax_dna),
            ],
            axis=-1,
        )
        axes[row_i, 2].imshow(rgb)
        axes[row_i, 2].set_title(f"FOV {fov_num} — Overlay (red=H, green=outlines, blue=DNA)")
        axes[row_i, 2].axis("off")

    fig.tight_layout()
    return _finish(fig, out_path, show)


def build_label_to_fov(labels: np.ndarray) -> Dict[int, int]:
    """Map each nonzero label value to its decoded FOV (for per-FOV plots)."""
    from .pairing import unpair_szudzik

    unique_labels = np.unique(labels[labels > 0])
    unique_fovs, _ = unpair_szudzik(unique_labels)
    return dict(zip(unique_labels.tolist(), unique_fovs.tolist()))

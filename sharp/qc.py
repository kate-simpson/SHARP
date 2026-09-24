"""Quality-control utilities: overlay TIFFs and collision / match summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import tifffile
from skimage.segmentation import find_boundaries

from .pairing import unpair_szudzik


def save_random_patches_pdf(
    fixed: np.ndarray,
    moving_warped: np.ndarray,
    out_path,
    *,
    n: int = 6,
    patch_um: float = 512.0,
    work_mpp: float = 1.0,
    seed: int = 0,
    tissue_threshold: float = 0.05,
) -> Optional[Path]:
    """Save a PDF of ``n`` random tissue patches comparing fixed vs warped moving.

    Each row is one patch with three columns: fixed (DNA, grayscale), warped
    hematoxylin (grayscale), and a red/blue overlay (red = hematoxylin, blue =
    DNA). Where registration is good the two channels overlap and nuclei look
    purple; where it is off you see separated red and blue dots.

    Patch centers are sampled from tissue regions (``fixed > tissue_threshold``)
    so patches land on real tissue, not background, with a fixed ``seed`` so the
    selection is reproducible. 512 um, the default, is about one CosMx field of
    view. Returns the output path, or None if there
    is no tissue to sample.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    rng = np.random.default_rng(seed)
    patch_px = max(1, int(patch_um / work_mpp))
    H, W = fixed.shape

    ys, xs = np.where(fixed > tissue_threshold)
    if ys.size == 0:
        return None

    out_path = Path(out_path)
    with PdfPages(out_path) as pdf:
        fig, axes = plt.subplots(n, 3, figsize=(11, 3.5 * n))
        if n == 1:
            axes = axes[None, :]
        for i in range(n):
            idx = rng.integers(0, ys.size)
            cy, cx = int(ys[idx]), int(xs[idx])
            y0 = max(0, cy - patch_px // 2)
            x0 = max(0, cx - patch_px // 2)
            y1 = min(H, y0 + patch_px)
            x1 = min(W, x0 + patch_px)

            f_patch = fixed[y0:y1, x0:x1]
            m_patch = moving_warped[y0:y1, x0:x1]
            overlay = np.stack([
                np.clip(m_patch, 0, 1),
                np.zeros_like(f_patch),
                np.clip(f_patch, 0, 1),
            ], axis=-1)

            axes[i, 0].imshow(f_patch, cmap="gray")
            axes[i, 0].set_title(f"DNA @ ({cx}, {cy})", fontsize=9)
            axes[i, 1].imshow(m_patch, cmap="gray")
            axes[i, 1].set_title("Hematoxylin (warped)", fontsize=9)
            axes[i, 2].imshow(overlay)
            axes[i, 2].set_title("Overlay (red=H, blue=DNA)", fontsize=9)
            for j in range(3):
                axes[i, j].axis("off")
        fig.suptitle(
            f"Random FOV-sized patches ({patch_um:.0f} um) - look for purple overlap",
            fontsize=11,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.99))
        pdf.savefig(fig)
        plt.close(fig)
    return out_path


# --------------------------------------------------------------------------- #
# overlay TIFF
# --------------------------------------------------------------------------- #
# former name, kept as an alias
save_random_fov_patches_pdf = save_random_patches_pdf


def save_three_channel_tiff(
    path: Path,
    dna: np.ndarray,
    hematoxylin: np.ndarray,
    labels: np.ndarray,
    downsample: int = 1,
) -> Path:
    """Write an RGB QC TIFF: R=hematoxylin, G=label outlines, B=DNA."""
    d = dna[::downsample, ::downsample]
    h = hematoxylin[::downsample, ::downsample]
    lb = labels[::downsample, ::downsample]
    bnd = find_boundaries(lb, mode="outer").astype(np.uint8) * 255
    rgb = np.stack(
        [
            (np.clip(h, 0, 1) * 255).astype(np.uint8),
            bnd,
            (np.clip(d, 0, 1) * 255).astype(np.uint8),
        ],
        axis=-1,
    )
    tifffile.imwrite(path, rgb, photometric="rgb")
    return Path(path)


def save_work_canvases(
    out_dir: Path,
    dna_work: np.ndarray,
    h_work: np.ndarray,
    work_mpp: float = 1.0,
    name: str = "",
    levels: int = 5,
) -> Path:
    """Save the two working-canvas images as annotation-ready OME-TIFFs.

    Writes ``out_dir/work_canvases/{name_}dapi_work.ome.tif`` and
    ``{name_}he_work.ome.tif``: tiled, pyramidal, uint8, with the physical pixel
    size tagged so QuPath reports microns rather than pixels.

    These are the exact arrays handed to ANTs -- the fixed DNA/DAPI canvas and
    the *unwarped* hematoxylin moving canvas. They are what landmark annotation
    for target registration error needs, and they cannot be recovered from the
    overlay TIFFs, whose red channel holds the warped hematoxylin instead.

    Returns the directory written to.
    """
    canvas_dir = Path(out_dir) / "work_canvases"
    canvas_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{name}_" if name else ""

    def _u8(a: np.ndarray) -> np.ndarray:
        return (np.clip(np.asarray(a, dtype=np.float32), 0, 1) * 255).astype(np.uint8)

    def _write(path: Path, img: np.ndarray) -> None:
        opts = dict(tile=(512, 512), compression="zlib", photometric="minisblack")
        meta = {
            "axes": "YX",
            "PhysicalSizeX": float(work_mpp), "PhysicalSizeXUnit": "\u00b5m",
            "PhysicalSizeY": float(work_mpp), "PhysicalSizeYUnit": "\u00b5m",
        }
        with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tif:
            tif.write(img, subifds=max(levels - 1, 0), metadata=meta,
                      resolution=(1e4 / work_mpp, 1e4 / work_mpp),
                      resolutionunit="CENTIMETER", **opts)
            cur = img
            for _ in range(max(levels - 1, 0)):
                cur = cur[::2, ::2]
                tif.write(cur, subfiletype=1, **opts)

    _write(canvas_dir / f"{prefix}dapi_work.ome.tif", _u8(dna_work))
    _write(canvas_dir / f"{prefix}he_work.ome.tif", _u8(h_work))
    return canvas_dir


# --------------------------------------------------------------------------- #
# fov -> sample lookup (FOVs are disjoint across samples)
# --------------------------------------------------------------------------- #
def fov_to_sample_map(meta: pd.DataFrame, fov_col: str = "fov", sample_col: str = "sample") -> Dict:
    """Build a ``{fov: sample}`` lookup using the modal sample per FOV."""
    return (
        meta.groupby(fov_col)[sample_col]
        .agg(lambda x: x.mode().iloc[0])
        .to_dict()
    )


def total_cosmx_cells_per_sample(
    labels: np.ndarray, fov_to_sample: Dict
) -> Dict:
    """Count CosMx cells per sample directly from the labels image (or the
    1-D array of its label values, e.g. :attr:`LabelStats.ids`).

    This includes QC-failed cells (which never reach the metadata table), so it
    is the right denominator for unbiased match-rate reporting.
    """
    all_labvals = np.unique(labels[labels > 0]).astype(np.int64)
    all_fovs, _ = unpair_szudzik(all_labvals)
    all_samples = pd.Series(all_fovs).map(fov_to_sample)
    return all_samples.value_counts().to_dict()


# --------------------------------------------------------------------------- #
# collision / composition analysis
# --------------------------------------------------------------------------- #
def per_cell_composition(final: pd.DataFrame) -> pd.DataFrame:
    """One row per platform cell that received >= 1 nucleus, with its class makeup.

    Columns: ``cell_ID``, ``n_hn_nuclei`` (nuclei received), ``n_hn_classes``,
    ``dominant_hn_class`` (the most frequent class; ties go to the
    alphabetically first) and ``is_homogeneous``. Works for any platform.
    """
    cols = ["cell_ID", "n_hn_nuclei", "n_hn_classes", "dominant_hn_class",
            "is_homogeneous"]
    matched = final.loc[final["cell_ID"].notna(), ["cell_ID", "hovernext_class"]]
    if matched.empty:
        return pd.DataFrame(columns=cols)
    g = matched.groupby("cell_ID", sort=True)["hovernext_class"]
    n = g.size()
    k = g.nunique()
    counts = (
        matched.groupby(["cell_ID", "hovernext_class"]).size().rename("n")
        .reset_index()
        .sort_values(["cell_ID", "n", "hovernext_class"], ascending=[True, False, True])
    )
    dominant = counts.drop_duplicates("cell_ID").set_index("cell_ID")["hovernext_class"]
    out = pd.DataFrame({
        "n_hn_nuclei": n,
        "n_hn_classes": k,
        "dominant_hn_class": dominant.reindex(n.index),
        "is_homogeneous": k == 1,
    })
    out.index.name = "cell_ID"
    return out.reset_index()[cols]


# former name, kept as an alias
per_cosmx_cell_composition = per_cell_composition

def per_sample_match_summary(
    final: pd.DataFrame,
    meta: pd.DataFrame,
    labels: Optional[np.ndarray] = None,
    use_all_cosmx: bool = True,
) -> pd.DataFrame:
    """Per-sample HN -> CosMx match rates.

    When ``use_all_cosmx`` is True the denominator is every CosMx cell in the
    labels image (QC-passing + QC-failing), decoded by FOV. Otherwise it is the
    count of QC-passing cells in ``meta``.
    """
    fov_to_sample = fov_to_sample_map(meta)
    matched = final.dropna(subset=["cell_ID"]).copy()
    matched["sample_from_fov"] = matched["fov"].map(fov_to_sample)

    if use_all_cosmx:
        if labels is None:
            raise ValueError("labels image is required when use_all_cosmx=True")
        totals = total_cosmx_cells_per_sample(labels, fov_to_sample)
    else:
        totals = meta["sample"].value_counts().to_dict()

    # one row per (sample, cell): nuclei received, and whether they share a class
    per_cell = (
        matched.dropna(subset=["sample_from_fov"])
        .groupby(["sample_from_fov", "cell_ID"])["hovernext_class"]
        .agg(n_hn="size", n_classes="nunique")
    )
    rows = []
    for sample, pc in per_cell.groupby(level=0, sort=True):
        total = totals.get(sample)
        if not total:
            continue
        one = pc["n_hn"] == 1
        homogeneous_multi = (pc["n_hn"] >= 2) & (pc["n_classes"] == 1)
        rows.append(
            {
                "sample": sample,
                "total_cosmx_cells": total,
                "pct_with_any_HN": 100 * len(pc) / total,
                "pct_with_exactly_one_HN": 100 * int(one.sum()) / total,
                "pct_with_one_or_homogeneous": 100 * int((one | homogeneous_multi).sum()) / total,
            }
        )
    return pd.DataFrame(rows).round(1)


def hn_vs_celltype_crosstab(final: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Crosstab of nucleus morphology class against the platform's
    ``predicted_celltype``, for sole-occupant matches only. Works for any
    platform whose metadata carries ``predicted_celltype``; None otherwise.
    """
    if "predicted_celltype" not in final.columns:
        return None
    matched = final.dropna(subset=["cell_ID"])
    per_cell = matched["cell_ID"].value_counts()
    singletons = per_cell.index[per_cell == 1]
    s = matched[matched["cell_ID"].isin(singletons)].dropna(subset=["predicted_celltype"])
    if not len(s):
        return None
    return pd.crosstab(s["hovernext_class"], s["predicted_celltype"])

"""Interactive orientation picker: choose ``he_rot90_k`` / ``he_fliplr`` per
slide *before* paying for registration.

The pipeline orients the H&E as ``np.fliplr(np.rot90(rgb, k))`` (see
:func:`sharp.io_images._orient`). A wrong orientation does not error --
registration just converges to garbage and almost no nuclei land on a cell. This
module lets you eyeball the DNA next to every candidate H&E orientation and read
off the values to put in the config / manifest.

Two entry points:

* :func:`launch_orientation_picker` -- an ipywidgets panel (the "Shiny-like"
  app) that runs inline in a Jupyter / VS Code notebook. Click rotate / flip,
  watch the overlay update live, copy the resulting values.
* :func:`orientation_grid` -- a headless matplotlib figure showing all 8
  orientations at once with their ``(rot90_k, fliplr)`` labels; works anywhere,
  no widgets needed, and is saved to PNG.

Both load low-res thumbnails only, so they are fast and memory-light.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .config import RegistrationConfig
from .io_images import load_cosmx, _orient


# 8 unique orientations: (rot90_k in 0..3) x (fliplr False/True)
ORIENTATIONS = [(k, f) for k in range(4) for f in (False, True)]


@dataclass
class OrientationThumbs:
    """Low-res thumbnails used by the picker (no full-res data held)."""

    dna: np.ndarray            # float32 [0,1], CosMx DNA at thumbnail res
    he_rgb: np.ndarray         # uint8 (H,W,3), UNoriented H&E thumbnail
    he_src_mpp: float
    dna_src_mpp: float


def _load_he_thumbnail(
    he_pyramid: Path,
    he_full_mpp: float,
    he_pyramid_downsample: int,
    target_mpp: float,
) -> Tuple[np.ndarray, float]:
    """Load the H&E pyramid level closest to ``target_mpp`` as an RGB thumbnail
    (unoriented). Coarse target_mpp keeps this small and fast.
    """
    import tifffile

    with tifffile.TiffFile(he_pyramid) as tif:
        series = tif.series[0]
        best_level, best_diff = 0, np.inf
        for i in range(len(series.levels)):
            eff = he_full_mpp * (he_pyramid_downsample ** i)
            if abs(eff - target_mpp) < best_diff:
                best_diff, best_level = abs(eff - target_mpp), i
        try:
            rgb = series.levels[best_level].asarray()
        except Exception:
            from .io_images import _read_first_page_rgb
            rgb = _read_first_page_rgb(he_pyramid)
        src_mpp = he_full_mpp * (he_pyramid_downsample ** best_level)

    if rgb.shape[0] in (3, 4):
        rgb = np.moveaxis(rgb, 0, -1)
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    return rgb.astype(np.uint8), src_mpp


def load_orientation_thumbs(
    config: RegistrationConfig,
    thumb_mpp: float = 8.0,
) -> OrientationThumbs:
    """Load coarse DNA + H&E thumbnails for orientation picking.

    ``thumb_mpp`` (microns/pixel) controls thumbnail coarseness; 8 um/px gives a
    small overview that renders instantly. Uses the same pixel-size config the
    pipeline uses, so orientations correspond to real ``rot90_k``/``fliplr``.

    The CosMx DNA/labels zarrs must already exist -- either set explicitly on the
    config, or produced by a prior stitch (resolved from ``config.stitch``).
    """
    if config.platform == "xenium":
        # Only the DAPI image is needed to judge orientation, so skip polygon
        # rasterization entirely -- this makes the picker near-instant even on a
        # 388k-cell run.
        from .xenium import load_morphology, resolve_morphology_path, resolve_pixel_size

        mpp = resolve_pixel_size(config.xenium_dir, config.pixels.xenium_mpp)
        morph = config.xenium_morphology or resolve_morphology_path(config.xenium_dir)
        dna, _level, dna_src_mpp = load_morphology(
            morph, mpp, thumb_mpp, channel=config.xenium_dapi_channel
        )
    else:
        from .stitch import stitched_subpaths

        dna_zarr = config.cosmx_zarr_dna
        labels_zarr = config.cosmx_zarr_labels
        if (dna_zarr is None or labels_zarr is None) and config.stitch is not None:
            d, l = stitched_subpaths(config.stitch.output_zarr)
            dna_zarr = dna_zarr or d
            labels_zarr = labels_zarr or l
        if dna_zarr is None or labels_zarr is None:
            raise ValueError(
                "Need stitched CosMx zarrs to pick orientation. Set cosmx_zarr_dna/"
                "cosmx_zarr_labels, or provide config.stitch pointing at an existing "
                "stitched output. (Run stitching before the orientation picker.)"
            )
        cosmx = load_cosmx(
            dna_zarr, labels_zarr,
            cosmx_mpp=config.pixels.cosmx_mpp, work_mpp=thumb_mpp,
        )
        dna, dna_src_mpp = cosmx.dna, cosmx.src_mpp

    he_rgb, he_src_mpp = _load_he_thumbnail(
        config.he_pyramid, config.pixels.he_full_mpp,
        config.pixels.he_pyramid_downsample, thumb_mpp,
    )
    return OrientationThumbs(
        dna=dna, he_rgb=he_rgb,
        he_src_mpp=he_src_mpp, dna_src_mpp=dna_src_mpp,
    )


def orientation_grid(
    config: RegistrationConfig,
    thumb_mpp: float = 8.0,
    save_path: Optional[Path] = None,
    show: bool = True,
):
    """Render DNA + all 8 H&E orientations in one figure (headless-friendly).

    Look for the orientation whose tissue shape matches the DNA panel, then use
    its ``(rot90_k, fliplr)`` label in your config. Returns the matplotlib
    figure; also saves a PNG if ``save_path`` is given.
    """
    import matplotlib.pyplot as plt

    thumbs = load_orientation_thumbs(config, thumb_mpp)
    fig, axes = plt.subplots(3, 3, figsize=(13, 13))
    axes = axes.ravel()

    axes[0].imshow(thumbs.dna, cmap="gray", vmin=0, vmax=0.6)
    axes[0].set_title("CosMx DNA (TARGET)", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    for ax, (k, f) in zip(axes[1:], ORIENTATIONS):
        oriented = _orient(thumbs.he_rgb, k, f)
        ax.imshow(oriented)
        ax.set_title(f"rot90_k={k}, fliplr={f}", fontsize=10)
        ax.axis("off")

    fig.suptitle(
        f"{config.slide_id}: pick the H&E orientation matching the DNA target",
        fontsize=13,
    )
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=110, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def launch_orientation_picker(
    config: RegistrationConfig,
    thumb_mpp: float = 8.0,
    overlay: bool = True,
):
    """Launch an inline ipywidgets orientation picker (Jupyter / VS Code).

    Controls: rotate left/right, toggle horizontal/vertical flip. The DNA and the
    currently-oriented H&E are shown side by side (and optionally overlaid), with
    the resulting ``he_rot90_k`` / ``he_fliplr`` shown live so you can copy them
    into your config or manifest.

    Returns a dict-like handle whose ``.values`` gives the current
    ``(rot90_k, fliplr)`` after you close/stop interacting. Falls back to
    :func:`orientation_grid` if ipywidgets isn't available.
    """
    try:
        import ipywidgets as widgets
        from IPython.display import display
        import matplotlib.pyplot as plt
    except Exception:
        print("ipywidgets/IPython not available -- showing the static grid instead.")
        orientation_grid(config, thumb_mpp)
        return None

    thumbs = load_orientation_thumbs(config, thumb_mpp)
    state = {"rot90_k": int(config.he_rot90_k), "fliplr": bool(config.he_fliplr)}

    out = widgets.Output()

    def _render():
        with out:
            out.clear_output(wait=True)
            oriented = _orient(thumbs.he_rgb, state["rot90_k"], state["fliplr"])
            ncols = 3 if overlay else 2
            fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))
            axes[0].imshow(thumbs.dna, cmap="gray", vmin=0, vmax=0.6)
            axes[0].set_title("CosMx DNA (target)")
            axes[0].axis("off")
            axes[1].imshow(oriented)
            axes[1].set_title(
                f"H&E  rot90_k={state['rot90_k']}, fliplr={state['fliplr']}"
            )
            axes[1].axis("off")
            if overlay:
                # resize oriented H&E (as grayscale) onto the DNA canvas for a
                # rough alignment check
                from skimage.transform import resize
                from skimage.color import rgb2gray

                he_gray = rgb2gray(oriented)
                he_rs = resize(he_gray, thumbs.dna.shape, preserve_range=True)
                rgb = np.zeros((*thumbs.dna.shape, 3), dtype=np.float32)
                rgb[..., 0] = np.clip(thumbs.dna / max(thumbs.dna.max(), 1e-6), 0, 1)
                rgb[..., 1] = np.clip(1 - he_rs / max(he_rs.max(), 1e-6), 0, 1)
                axes[2].imshow(rgb)
                axes[2].set_title("overlay (DNA=red, H&E=green)")
                axes[2].axis("off")
            fig.tight_layout()
            plt.show()

    def rotate_left(_):
        state["rot90_k"] = (state["rot90_k"] + 1) % 4
        _render()

    def rotate_right(_):
        state["rot90_k"] = (state["rot90_k"] - 1) % 4
        _render()

    def flip_h(_):
        state["fliplr"] = not state["fliplr"]
        _render()

    def reset(_):
        state["rot90_k"], state["fliplr"] = 1, True
        _render()

    b_left = widgets.Button(description="⟲ rotate left (k+1)")
    b_right = widgets.Button(description="⟳ rotate right (k-1)")
    b_flip = widgets.Button(description="⇋ toggle flip")
    b_reset = widgets.Button(description="reset (1, True)")
    b_left.on_click(rotate_left)
    b_right.on_click(rotate_right)
    b_flip.on_click(flip_h)
    b_reset.on_click(reset)

    controls = widgets.HBox([b_left, b_right, b_flip, b_reset])
    display(widgets.VBox([controls, out]))
    _render()

    return state

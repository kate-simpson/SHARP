"""Platform adapters: one loading contract for CosMx and Xenium.

Registration, centroid warping, and QC never need to know which instrument
produced the data -- they need a normalized DAPI/DNA image, an integer label
raster in the same frame, and a rule for turning label integers back into
``cell_ID``. This module is the single place where platform differences live.

Adding a third platform (MERSCOPE, Visium HD, ...) means writing one
``_load_<platform>`` function here plus a decoder in :mod:`sharp.labels`;
nothing else in the package should need to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .labels import LabelDecoder, LookupDecoder, SzudzikDecoder

SUPPORTED_PLATFORMS = ("cosmx", "xenium")


@dataclass
class PlatformInputs:
    """Normalized spatial-platform imagery at working resolution.

    Attributes
    ----------
    dna:
        Nuclear stain (CosMx DNA / Xenium DAPI), float32 in [0, 1].
    labels:
        uint32 segmentation raster in the same frame and shape as ``dna``.
    decoder:
        Turns label values into ``cell_ID`` (see :mod:`sharp.labels`).
    level_used, src_mpp:
        Which pyramid level was read and its native mpp, for the manifest.
    platform:
        ``"cosmx"`` or ``"xenium"``.
    extra:
        Platform-specific detail worth recording (e.g. which Xenium boundary
        file was rasterized).
    """

    dna: np.ndarray
    labels: np.ndarray
    decoder: LabelDecoder
    level_used: int
    src_mpp: float
    platform: str
    extra: Dict = None

    def __post_init__(self):
        if self.extra is None:
            self.extra = {}
        if self.dna.shape != self.labels.shape:
            raise ValueError(
                f"DNA {self.dna.shape} and labels {self.labels.shape} must share "
                "a frame; this usually means the label raster was built against "
                "a different pyramid level or work_mpp."
            )

    @property
    def has_fov(self) -> bool:
        return self.decoder.has_fov

    @property
    def n_cells(self) -> int:
        return self.decoder.n_cells(self.labels)


# --------------------------------------------------------------------------- #
# per-platform loaders
# --------------------------------------------------------------------------- #
def _load_cosmx(config, *, dna_zarr, labels_zarr) -> PlatformInputs:
    from .io_images import load_cosmx

    # Explicit arguments win (the pipeline passes what the stitcher produced);
    # otherwise the config's own paths, so `load_platform(config)` works on its
    # own for an already-stitched slide.
    if dna_zarr is None:
        dna_zarr = getattr(config, "cosmx_zarr_dna", None)
    if labels_zarr is None:
        labels_zarr = getattr(config, "cosmx_zarr_labels", None)
    if dna_zarr is None or labels_zarr is None:
        raise ValueError(
            "CosMx needs the stitched DNA and labels zarrs: set cosmx_zarr_dna "
            "and cosmx_zarr_labels on the config (stitch first with "
            "stitch_cosmx if you have only the raw fields of view)."
        )
    imgs = load_cosmx(dna_zarr, labels_zarr, config.cosmx_mpp, config.work_mpp)
    return PlatformInputs(
        dna=imgs.dna,
        labels=imgs.labels,
        decoder=SzudzikDecoder(slide_id=config.slide_id),
        level_used=imgs.level_used,
        src_mpp=imgs.src_mpp,
        platform="cosmx",
        extra={"zarr_dna": str(dna_zarr), "zarr_labels": str(labels_zarr)},
    )


def _load_xenium(config) -> PlatformInputs:
    from .xenium import load_xenium

    if config.xenium_dir is None and config.xenium_morphology is None:
        raise ValueError(
            "platform='xenium' requires `xenium_dir` (the Xenium output folder), "
            "or explicit `xenium_morphology` + `xenium_boundaries_path`."
        )

    xi = load_xenium(
        config.xenium_dir,
        work_mpp=config.work_mpp,
        boundaries=config.xenium_boundaries,
        xenium_mpp=config.pixels.xenium_mpp,
        morphology_path=config.xenium_morphology,
        boundaries_path=config.xenium_boundaries_path,
        channel=config.xenium_dapi_channel,
    )
    return PlatformInputs(
        dna=xi.dna,
        labels=xi.labels,
        decoder=LookupDecoder(int_to_cell_id=xi.int_to_cell_id),
        level_used=xi.level_used,
        src_mpp=xi.src_mpp,
        platform="xenium",
        extra={
            "boundaries": xi.boundaries_used,
            "xenium_mpp": xi.xenium_mpp,
            "n_polygons_rasterized": len(xi.int_to_cell_id),
        },
    )


def load_platform(config, *, dna_zarr=None, labels_zarr=None, verbose: bool = False) -> PlatformInputs:
    """Load whichever platform ``config.platform`` names.

    ``dna_zarr`` / ``labels_zarr`` are only consulted for CosMx, where the
    pipeline may have resolved them by running the stitcher first; when
    omitted, the config's ``cosmx_zarr_dna`` / ``cosmx_zarr_labels`` are used.
    """
    platform = getattr(config, "platform", "cosmx")
    if platform == "cosmx":
        return _load_cosmx(config, dna_zarr=dna_zarr, labels_zarr=labels_zarr)
    if platform == "xenium":
        return _load_xenium(config)
    raise ValueError(
        f"Unknown platform {platform!r}; expected one of {SUPPORTED_PLATFORMS}"
    )


def load_platform_metadata(
    config, slide_tissue_name: Optional[str] = None, slide_col: str = "Run_Tissue_name",
) -> Optional["object"]:
    """Load the platform's per-cell metadata table, or None if not configured.

    CosMx: the metadata CSV named by ``meta_path``.
    Xenium: ``cells.csv.gz`` -- taken from ``meta_path`` if set, otherwise
    located inside ``xenium_dir`` automatically.

    A CosMx metadata CSV often pools several runs, whose cell identifiers
    collide (field and cell numbers restart each run). ``slide_tissue_name``,
    defaulting to the config's, restricts the table to one run so the join key
    is unique; the pipeline passes the name it derived from ``sample_token``
    when the config leaves it unset.
    """
    import pandas as pd
    from pathlib import Path

    platform = getattr(config, "platform", "cosmx")

    if platform == "xenium":
        from .xenium import load_cells_metadata

        path = config.meta_path
        if path is None and config.xenium_dir is not None:
            for name in ("cells.csv.gz", "cells.parquet", "cells.csv"):
                cand = Path(config.xenium_dir) / name
                if cand.exists():
                    path = cand
                    break
        if path is None or not Path(path).exists():
            return None
        return load_cells_metadata(path)

    if config.meta_path is None or not Path(config.meta_path).exists():
        return None
    meta = pd.read_csv(config.meta_path)

    slide = slide_tissue_name if slide_tissue_name is not None else getattr(
        config, "slide_tissue_name", None)
    if slide is not None and slide_col in meta.columns:
        scoped = meta[meta[slide_col].astype(str) == str(slide)]
        if scoped.empty:
            seen = sorted(meta[slide_col].astype(str).unique())[:5]
            raise ValueError(
                f"no metadata rows with {slide_col} == {slide!r}; the column "
                f"holds {meta[slide_col].nunique()} value(s), e.g. {seen}."
            )
        return scoped
    return meta

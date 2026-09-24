"""Configuration objects for the SHARP pipeline (CosMx or Xenium to H&E)."""

from __future__ import annotations

import warnings

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:  # avoid a circular import; hovernext imports from config
    from .hovernext import HoverNextConfig
    from .stitch import StitchConfig


# --------------------------------------------------------------------------- #
# Hover-Next class taxonomies
# --------------------------------------------------------------------------- #
# Hover-Next's class vocabulary depends on which weights produced the run, so
# these maps are reference data, not configuration you normally need to set.
# Since v0.9.4 the package DISCOVERS classes by globbing ``pred_*.tsv`` in the
# output directory (see :func:`sharp.hovernext.discover_class_files`), which
# means any checkpoint works -- including ones trained after this was written.
#
# The named maps below are kept for three purposes only:
#   1. ``require_all=True`` validation, which needs an expected set.
#   2. Naming the taxonomy in the manifest, so a matched CSV six months from now
#      says which vocabulary its `nucleus_class` values come from.
#   3. Warning when a run's discovered classes match no known taxonomy.

# Lizard-Mitosis (``lizard_convnextv2_{large,base,tiny}``). Colon H&E; the six
# Lizard classes plus mitosis.
HN_CLASSES_LIZARD: Dict[str, str] = {
    "epithelial": "pred_epithelial-cell.tsv",
    "connective": "pred_connective-tissue-cell.tsv",
    "eosinophil": "pred_eosinophil.tsv",
    "lymphocyte": "pred_lymphocyte.tsv",
    "mitosis": "pred_mitosis.tsv",
    "neutrophil": "pred_neutrophil.tsv",
    "plasma": "pred_plasma-cell.tsv",
}

# PanNuke (``pannuke_convnextv2_tiny_{1,2,3}``). 19 tissue types; five classes.
# NOTE: the filenames here are a best-effort guess at Hover-Next's PanNuke
# output naming and have NOT been verified against a real run. They are used
# only for `require_all=True` and for labelling the taxonomy -- discovery does
# not depend on them, so a wrong guess degrades a warning message, not a run.
# Correct them via `hn_pannuke_class_files=` on RegistrationConfig, or edit here
# once you have seen a real PanNuke output directory.
HN_CLASSES_PANNUKE: Dict[str, str] = {
    "neoplastic": "pred_neoplastic.tsv",
    "inflammatory": "pred_inflammatory.tsv",
    "connective": "pred_connective.tsv",
    "dead": "pred_dead.tsv",
    "epithelial": "pred_epithelial.tsv",
}

#: Named taxonomies, consulted in order when inferring which one a directory of
#: ``pred_*.tsv`` files belongs to.
KNOWN_HN_TAXONOMIES: Dict[str, Dict[str, str]] = {
    "lizard": HN_CLASSES_LIZARD,
    "pannuke": HN_CLASSES_PANNUKE,
}

#: Back-compat alias. Prior to v0.9.4 this was *the* class map and the only
#: taxonomy the package could read. It is no longer used as a default anywhere;
#: passing it explicitly still works and still pins you to Lizard.
DEFAULT_HN_CLASS_FILES: Dict[str, str] = HN_CLASSES_LIZARD


def taxonomy_for_checkpoint(checkpoint: Optional[str]) -> Optional[str]:
    """Guess the class taxonomy from a Hover-Next checkpoint id.

    Returns ``"lizard"``, ``"pannuke"``, or ``None`` when the id is unfamiliar.
    Ensemble strings (``"pannuke_convnextv2_tiny_1,..._2"``) resolve on their
    first element. This is only ever a *hint* -- what the run actually wrote on
    disk always wins.
    """
    if not checkpoint:
        return None
    first = str(checkpoint).split(",")[0].strip().lower()
    for name in KNOWN_HN_TAXONOMIES:
        if first.startswith(name):
            return name
    return None


def class_files_for_checkpoint(checkpoint: Optional[str]) -> Optional[Dict[str, str]]:
    """Expected class -> filename map for a checkpoint, or ``None`` if unknown."""
    tax = taxonomy_for_checkpoint(checkpoint)
    return dict(KNOWN_HN_TAXONOMIES[tax]) if tax else None


#: Raised wherever a configuration needs the H&E pixel size and has none.
MISSING_HE_MPP_MESSAGE = (
    "PixelSizes.he_full_mpp is required and has no default. Set it to the "
    "FULL-RESOLUTION pixel size of the H&E in um/px, e.g. "
    "RegistrationConfig(..., pixels=PixelSizes(he_full_mpp=...)). Read it from "
    "the file with read_he_pixel_size_detail(path) and check its source, or take "
    "it from the scanner's record. Do not substitute a typical value: a wrong "
    "one rescales every coordinate."
)

#: Shown when a configuration disables SyN (``affine_only=True``).
AFFINE_ONLY_WARNING = (
    "SyN, the final step in the registration cascade, has been disabled. This "
    "is not recommended as some regions may remain unaligned after affine."
)


@dataclass
class PixelSizes:
    """Pixel sizes (microns per pixel) for each input modality.

    Parameters
    ----------
    cosmx_mpp:
        Native CosMx pixel size at pyramid level 0.
    xenium_mpp:
        Native Xenium morphology pixel size. Leave ``None`` to auto-detect from
        ``experiment.xenium`` (preferred) or the morphology OME-XML; set it only
        to override. Xenium Prime is 0.2125 um/px, original Xenium 0.2138.
    he_full_mpp:
        Full-resolution H&E pixel size (um/px). REQUIRED -- there is no
        default, because an assumed value rescales every coordinate by a
        constant factor, and the alignment then looks plausible locally and is
        wrong globally. Read it from the file with
        :func:`sharp.io_images.read_he_pixel_size_detail` and check its source,
        or take it from the scanner's own record. Nucleus centroids (Hover-Next
        or a points table) are expected in this coordinate frame.
    he_pyramid_downsample:
        Linear downsample factor between consecutive levels of the H&E
        OME-TIFF pyramid.
    work_mpp:
        Working resolution used for registration. All modalities are resampled
        to this isotropic pixel size.
    """

    cosmx_mpp: float = 0.1203
    xenium_mpp: Optional[float] = None
    he_full_mpp: Optional[float] = None
    he_pyramid_downsample: int = 4
    work_mpp: float = 1.0

    def __post_init__(self) -> None:
        if self.he_full_mpp is not None:
            val = float(self.he_full_mpp)
            if not val > 0:
                raise ValueError(
                    "he_full_mpp must be a positive pixel size in um/px, got "
                    f"{self.he_full_mpp!r}"
                )
            self.he_full_mpp = val


@dataclass
class RegistrationConfig:
    """Top-level configuration for one registration run.

    Paths default to ``None`` so the object can also be constructed purely for
    its numeric parameters (e.g. when re-applying saved transforms). The
    pipeline functions validate the specific paths they require.

    ``pixels.he_full_mpp`` has no default: construction fails if ``he_pyramid``
    is set without it, and any use of :attr:`he_full_mpp` fails while it is
    unset.
    """

    # ----- which spatial platform produced the data -----
    # "cosmx" (default) or "xenium". Determines how the DNA/DAPI image and the
    # segmentation label raster are loaded, and how label values decode back to
    # cell_IDs. Everything after loading is platform-agnostic.
    platform: str = "cosmx"

    # ----- input paths -----
    # CosMx DNA + labels zarrs. May be left None if `stitch` (below) is provided;
    # in that case the pipeline stitches first and derives these subpaths.
    cosmx_zarr_dna: Optional[Path] = None
    cosmx_zarr_labels: Optional[Path] = None
    # Xenium output folder (the one containing experiment.xenium,
    # morphology_focus.ome.tif, and *_boundaries.csv.gz). Used when
    # platform == "xenium".
    xenium_dir: Optional[Path] = None
    # Which polygons to rasterize into the label image: "nucleus" (default) or
    # "cell". Nucleus polygons match nucleus-detecting segmenters (Hover-Next
    # and similar) more tightly and collide less; whole-cell polygons catch more
    # nuclei at the cost of ambiguity.
    xenium_boundaries: str = "nucleus"
    # Optional explicit overrides if your export doesn't use standard filenames.
    xenium_morphology: Optional[Path] = None
    xenium_boundaries_path: Optional[Path] = None
    # Plane index of DAPI in a multi-channel morphology stack (Xenium 5K /
    # multimodal segmentation). DAPI is channel 0 by convention.
    xenium_dapi_channel: int = 0

    he_pyramid: Optional[Path] = None
    # Optional per-cell metadata table.
    #   CosMx : cell-type metadata CSV (must contain a `cell_ID` column).
    #   Xenium: cells.csv.gz -- auto-located inside `xenium_dir` if left None.
    # If None or missing, the cell-type join is skipped and the matched output
    # still carries decoded cell_ID / fov for every nucleus.
    meta_path: Optional[Path] = None
    # Path to an existing Hover-Next output directory (adopt mode). May be left
    # None if `hovernext` (below) is provided to run inference instead.
    hovernext_dir: Optional[Path] = None
    out_dir: Path = Path("registration_out")

    # Optional Hover-Next inference configuration. When set, the pipeline will
    # run (or reuse) inference and use its output directory, overriding
    # `hovernext_dir`. Typed as a forward reference to avoid a circular import.
    hovernext: Optional["HoverNextConfig"] = None

    # ----- Nucleus annotation source -----
    # Which segmentation provides the nuclei to match. One of:
    #   "hovernext" (default): run inference (via `hovernext`) or adopt an
    #                existing output directory (`hovernext_dir`).
    #   "points"   : read a table of nucleus centroids written by any other
    #                detector (`points_path`; see sharp.points.load_points).
    annotation_source: str = "hovernext"

    # Points-table options (used when annotation_source == "points"). One row
    # per nucleus, with centroids in FULL-RESOLUTION H&E pixel coordinates --
    # the frame of `he_full_mpp`. CSV, TSV and Parquet are read.
    points_path: Optional[Path] = None
    points_x_col: str = "x"
    points_y_col: str = "y"
    points_class_col: Optional[str] = None     # None = unclassified
    points_id_col: Optional[str] = None        # None = generated ids

    # Optional CosMx stitching configuration. When set, the pipeline runs (or
    # reuses) `stitch-images` first and derives `cosmx_zarr_dna` /
    # `cosmx_zarr_labels` from the stitched output if they are not already set.
    stitch: Optional["StitchConfig"] = None

    # ----- numeric parameters -----
    pixels: PixelSizes = field(default_factory=PixelSizes)

    # ----- slide identifier used to build cell_ID = c_<slide>_<fov>_<cell> -----
    slide_id: int = 1

    # ----- H&E orientation applied to match the CosMx DNA frame -----
    # Expressed as (rot90_k, fliplr). The default reproduces the v3 notebook's
    # ``np.fliplr(np.rot90(he, k=1, axes=(0, 1)))``.
    he_rot90_k: int = 1
    he_fliplr: bool = True

    # ----- per-sample masking (optional) -----
    # When `sample_token` is set, the stitched CosMx DNA + labels are masked to
    # just that sample's FOVs (looked up from the metadata, scoped to the slide
    # named by `slide_tissue_name`): other samples' pixels are zeroed and the
    # full frame is kept, so a slide carrying two samples can be registered one
    # sample at a time without changing the canvas geometry. Requires
    # `meta_path` (for the FOV lookup). If `slide_tissue_name` is None it is
    # auto-derived from the metadata by matching `sample_token`.
    sample_token: Optional[str] = None
    # Also scopes the metadata join: a pooled CSV covering several runs
    # repeats cell identifiers, and an unscoped join would multiply rows.
    slide_tissue_name: Optional[str] = None

    # Mask-constrained registration: restrict the ANTs similarity metric to
    # foreground tissue on both DNA and H&E, so background hematoxylin stain and
    # missing/extra tissue can't drag the rigid alignment off. Off by default
    # (the metric sees the whole canvas); enable per-slide for the cases where
    # rigid lands in the wrong basin.
    use_tissue_mask: bool = False

    # Drop specific CosMx FOVs from the DNA/labels (missing-tissue fix): when
    # the CosMx DNA contains tissue that is absent from the paired H&E, list
    # those FOV numbers here so the DNA footprint matches the H&E and the rigid
    # init lines up. Full frame preserved (no crop).
    drop_fovs: Optional[List[int]] = None

    # Crop the H&E (moving image) before registration (background-stain fix):
    # (row0, row1, col0, col1) in the oriented, work-resolution H&E frame. Only
    # the moving image is cropped, so the DNA/label/nuclei coordinate frame is
    # untouched and the rigid transform absorbs the shift. None = no crop.
    # Bounds are in the oriented H&E's own working-resolution frame;
    # he_crop_bounds_from_run(artifacts) suggests them from a finished run.
    he_crop: Optional[tuple] = None

    # Report foreground overlap (Dice and IoU) with the registration scores.
    # Set False where the instrument imaged only part of the section, or the
    # H&E holds tissue the run never covered: Dice is then capped by the
    # coverage fraction however good the alignment, so it reads as a problem
    # that isn't one. Mutual information and edge correlation are unaffected.
    report_dice: bool = True

    # Rigid-stage seeding. "com" (default; "translation" is a synonym) seeds
    # the rigid stage with a translation-only FFT cross-correlation of the two
    # tissue masks, which fixes the "H&E flung to the side" failure when tissue
    # starts far apart in the padded canvas. There is no rotation search, so the
    # orientation must already be right. "identity" disables seeding.
    initial_align: str = "com"
    # Skip SyN, the deformable last stage of the cascade. The affine result is
    # then used, and saved, as the "syn" stage, so everything downstream runs
    # unchanged; the manifest records AFFINE_ONLY. Not recommended: affine
    # cannot correct local distortion, so some regions may remain unaligned.
    affine_only: bool = False

    # If a previous run in this out_dir saved transforms, reuse them instead of
    # re-registering (ANTs SyN is by far the slowest stage). Reuse only happens
    # when the saved manifest agrees with the current config on everything that
    # affects geometry -- platform, work_mpp, he_full_mpp, pyramid downsample,
    # orientation, and canvas shape -- and when every transform file is still on
    # disk. Any mismatch re-registers and says why.
    reuse_transforms: bool = True

    # ----- Hover-Next class file map -----
    # None (the default, since v0.9.4) means DISCOVER the classes by globbing
    # `pred_*.tsv` in the Hover-Next output directory, so any checkpoint works
    # without configuration. Set an explicit {class: filename} dict only to pin
    # a specific vocabulary -- doing so makes a mismatched output directory fail
    # loudly instead of loading whatever happens to be there.
    hn_class_files: Optional[Dict[str, str]] = None

    # When True, append the annotation source (and Hover-Next checkpoint) to the
    # matched-output filenames, so running two checkpoints into one `out_dir`
    # produces `nuclei_to_xenium_matched__hovernext-pannuke...csv` rather than
    # silently overwriting. Default False preserves pre-0.9.4 filenames.
    tag_outputs_with_source: bool = False

    # ----- matching quality control -----
    # Mean cell diameter of the tissue, in um, for the centroid-distance
    # criterion (> 99% of one-to-one pairs within half of it). None estimates
    # it from the whole-cell segmentation (CosMx, or Xenium with cell
    # boundaries) or from the platform metadata's `cell_area` column.
    mean_cell_diameter_um: Optional[float] = None

    def __post_init__(self) -> None:
        # Coerce any string paths to Path and normalize the output dir.
        for attr in (
            "cosmx_zarr_dna",
            "cosmx_zarr_labels",
            "xenium_dir",
            "xenium_morphology",
            "xenium_boundaries_path",
            "he_pyramid",
            "meta_path",
            "hovernext_dir",
            "points_path",
            "out_dir",
        ):
            val = getattr(self, attr)
            if val is not None and not isinstance(val, Path):
                setattr(self, attr, Path(val))

        if self.platform not in ("cosmx", "xenium"):
            raise ValueError(
                f"platform must be 'cosmx' or 'xenium', got {self.platform!r}"
            )
        if self.xenium_boundaries not in ("nucleus", "cell"):
            raise ValueError(
                "xenium_boundaries must be 'nucleus' or 'cell', got "
                f"{self.xenium_boundaries!r}"
            )
        if self.platform == "xenium":
            _cosmx_only = {
                "sample_token": self.sample_token,
                "drop_fovs": self.drop_fovs,
                "stitch": self.stitch,
            }
            set_opts = [k for k, v in _cosmx_only.items() if v]
            if set_opts:
                raise ValueError(
                    "These options are CosMx-only (they depend on FOVs or the "
                    f"CosMx stitcher) but platform='xenium': {sorted(set_opts)}. "
                    "For Xenium, crop with `he_crop` instead."
                )
        if self.annotation_source not in ("hovernext", "points"):
            raise ValueError(
                "annotation_source must be 'hovernext' or 'points', got "
                f"{self.annotation_source!r}"
            )
        # Fail at construction, not after the platform imagery has loaded.
        if self.he_pyramid is not None and self.pixels.he_full_mpp is None:
            raise ValueError(MISSING_HE_MPP_MESSAGE)
        if self.affine_only:
            # stacklevel 3: past __post_init__ and the generated __init__, so
            # the warning points at the line that built the config
            warnings.warn(AFFINE_ONLY_WARNING, UserWarning, stacklevel=3)

    # convenience pass-throughs
    @property
    def cosmx_mpp(self) -> float:
        return self.pixels.cosmx_mpp

    @property
    def xenium_mpp(self) -> Optional[float]:
        return self.pixels.xenium_mpp

    @property
    def he_full_mpp(self) -> float:
        if self.pixels.he_full_mpp is None:
            raise ValueError(MISSING_HE_MPP_MESSAGE)
        return self.pixels.he_full_mpp

    @property
    def he_pyramid_downsample(self) -> int:
        return self.pixels.he_pyramid_downsample

    @property
    def work_mpp(self) -> float:
        return self.pixels.work_mpp

    def ensure_out_dir(self) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self.out_dir

"""High-level orchestration tying the stages into one runnable pipeline."""

from __future__ import annotations

import time
import warnings
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import RegistrationConfig
from .hovernext import HoverNextConfig, get_hovernext_dir
from .io_images import (
    CosmxImages,
    HEImages,
    load_cosmx,
    load_he,
    pad_to_common_canvas,
)
from .platforms import PlatformInputs, load_platform, load_platform_metadata
from .points import (
    build_final_dataframe,
    meta_columns_for,
    decode_cell_ids,
    join_metadata,
    load_hovernext,
    orient_points_to_moving,
    read_labvals,
    warp_centroids,
    check_centroid_frame,
)
from .progress import Progress
from .stitch import StitchConfig, stitch_cosmx, stitched_subpaths
from .plots import (
    build_label_to_fov,
    plot_centroids_over_tissue,
    plot_fov_panels,
    plot_orientation_check,
    plot_registration_stage,
)
from .qc import (
    hn_vs_celltype_crosstab,
    per_cell_composition,
    per_sample_match_summary,
    save_three_channel_tiff,
    save_work_canvases,
    save_random_patches_pdf,
)
from .alignment_qc import capture_footprint
from .matching_qc import (
    LabelStats,
    centroid_distance,
    induced_offset_response,
    label_stats,
    match_metrics_in_footprint,
)
from .sample_mask import he_coverage_ratio
from .registration import (
    RegistrationResult,
    load_transforms,
    register,
    save_transforms,
    warp_image,
)


@dataclass
class PipelineArtifacts:
    """Everything a run produces, kept in memory for inspection / reuse."""

    config: RegistrationConfig
    platform_inputs: PlatformInputs
    he: HEImages
    dna_work: np.ndarray
    h_work: np.ndarray
    labels_work: np.ndarray
    canvas_shape: tuple
    registration: Optional[RegistrationResult]
    final: Optional[pd.DataFrame]
    manifest: Dict
    # capture footprint and the matching-quality summary written to the
    # manifest; None for registration-only runs
    footprint: Optional[np.ndarray] = None
    matching_quality: Optional[Dict] = None

    @property
    def cosmx(self) -> PlatformInputs:
        """Backwards-compatible alias for :attr:`platform_inputs`."""
        return self.platform_inputs


def write_manifest(
    config: RegistrationConfig,
    platform_inputs: PlatformInputs,
    he: HEImages,
    canvas_shape: tuple,
    saved_transforms: Dict[str, List[str]],
    path: Optional[Path] = None,
) -> Dict:
    """Assemble (and optionally write) the pipeline manifest JSON."""
    manifest = {
        "PLATFORM": platform_inputs.platform,
        "SOURCE_MPP": platform_inputs.src_mpp,
        "HE_FULL_MPP": config.he_full_mpp,
        "HE_PYRAMID_DOWNSAMPLE": config.he_pyramid_downsample,
        "WORK_MPP": config.work_mpp,
        "AFFINE_ONLY": bool(getattr(config, "affine_only", False)),
        "REPORT_DICE": bool(getattr(config, "report_dice", True)),
        "h_e_orientation": {"rot90_k": config.he_rot90_k, "fliplr": config.he_fliplr},
        "work_canvas_shape_HxW": list(canvas_shape),
        "source_level_used": platform_inputs.level_used,
        "he_pyramid_level_used": he.level_used,
        "ants_transforms": saved_transforms,
        "labval_encoding": platform_inputs.decoder.encoding,
        "has_fov": platform_inputs.has_fov,
        "platform_detail": platform_inputs.extra,
    }
    if platform_inputs.platform == "cosmx":
        manifest["COSMX_MPP"] = config.cosmx_mpp
        manifest["SLIDE_ID"] = config.slide_id
    if path is not None:
        with open(path, "w") as f:
            json.dump(manifest, f, indent=2)
    return manifest


def read_manifest(path: Path) -> Dict:
    with open(path) as f:
        return json.load(f)


def _resolve_cosmx_zarrs(config: RegistrationConfig, verbose: bool = True):
    """Decide where the CosMx DNA + labels zarrs come from.

    If ``config.stitch`` is set, run (or reuse) ``stitch-images`` and derive the
    DNA/labels subpaths from the stitched output -- unless explicit
    ``cosmx_zarr_dna`` / ``cosmx_zarr_labels`` were already provided, which take
    precedence. If no stitch config is set, the explicit paths are required.
    """
    if config.stitch is not None:
        out_zarr = stitch_cosmx(config.stitch, verbose=verbose)
        dna, labels = stitched_subpaths(out_zarr)
        # explicit paths win if the user set them
        dna = config.cosmx_zarr_dna or dna
        labels = config.cosmx_zarr_labels or labels
        # fail loudly if the stitcher's layout differs from the assumed
        # images/DNA + images/labels convention, rather than handing an empty
        # path to zarr.open downstream.
        missing = [str(p) for p in (dna, labels) if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(
                "Stitch completed but expected zarr subpaths were not found:\n  "
                + "\n  ".join(missing)
                + f"\nInspect the stitched output at {out_zarr} and either pass "
                "explicit cosmx_zarr_dna / cosmx_zarr_labels, or adjust "
                "stitched_subpaths() to match your napari-cosmx layout."
            )
        return dna, labels

    if config.cosmx_zarr_dna is None or config.cosmx_zarr_labels is None:
        raise ValueError(
            "No CosMx source configured: set `cosmx_zarr_dna` + "
            "`cosmx_zarr_labels` (existing stitched zarr), or `stitch` "
            "(StitchConfig to run stitch-images)."
        )
    return config.cosmx_zarr_dna, config.cosmx_zarr_labels


def _resolve_hovernext_dir(config: RegistrationConfig, verbose: bool = True) -> Path:
    """Decide where the Hover-Next segmentation comes from.

    Priority:
    1. ``config.hovernext`` (a HoverNextConfig) -> run inference or adopt the
       directory it names, via ``get_hovernext_dir``.
    2. ``config.hovernext_dir`` -> adopt that directory directly.
    """
    # `hn_class_files=None` means "discover from the output directory", so it
    # must be propagated as None rather than coerced -- dict(None) would raise
    # and dict({}) would be a vocabulary that matches nothing.
    cfg_class_files = getattr(config, "hn_class_files", None)
    cfg_class_files = dict(cfg_class_files) if cfg_class_files else None

    if config.hovernext is not None:
        hn_cfg = config.hovernext
        if hn_cfg.class_files is None and cfg_class_files is not None:
            hn_cfg.class_files = cfg_class_files
        return get_hovernext_dir(hn_cfg, verbose=verbose)

    if config.hovernext_dir is not None:
        hn_cfg = HoverNextConfig(
            output_dir=config.hovernext_dir, class_files=cfg_class_files
        )
        return get_hovernext_dir(hn_cfg, verbose=verbose)

    raise ValueError(
        "No Hover-Next source configured: set either `hovernext_dir` (existing "
        "output) or `hovernext` (HoverNextConfig to run inference)."
    )


def _default_fovs(labels: np.ndarray, n: int = 6) -> List[int]:
    """Pick up to ``n`` FOVs that exist in the labels image, spread across the
    decoded FOV range, for the per-FOV QC panels.
    """
    from .pairing import unpair_szudzik

    unique_labels = np.unique(labels[labels > 0])
    if unique_labels.size == 0:
        return []
    fovs = np.unique(unpair_szudzik(unique_labels)[0])
    if fovs.size <= n:
        return [int(f) for f in fovs]
    idx = np.linspace(0, fovs.size - 1, n).round().astype(int)
    return [int(fovs[i]) for i in idx]



# Manifest keys that must agree before saved transforms may be reused. These are
# exactly the quantities that change the geometry a transform was fitted in; if
# any differs, the transform is meaningless in the current frame.
_REUSE_KEYS = (
    "PLATFORM",
    "WORK_MPP",
    "HE_FULL_MPP",
    "HE_PYRAMID_DOWNSAMPLE",
)


def _reusable_transforms(
    out_dir: Path,
    config: RegistrationConfig,
    canvas_shape,
) -> tuple:
    """Return ``(RegistrationResult | None, reason)`` for transform reuse.

    Never raises: any problem reading or validating the manifest is reported as
    a reason to re-register, which is always the safe fallback.
    """
    manifest_path = Path(out_dir) / "pipeline_manifest.json"
    if not manifest_path.exists():
        return None, "no previous manifest in out_dir"

    try:
        with open(manifest_path) as f:
            man = json.load(f)
    except Exception as e:
        return None, f"manifest unreadable ({e})"

    current = {
        "PLATFORM": config.platform,
        "WORK_MPP": config.work_mpp,
        "HE_FULL_MPP": config.he_full_mpp,
        "HE_PYRAMID_DOWNSAMPLE": config.he_pyramid_downsample,
    }
    for key in _REUSE_KEYS:
        if key not in man:
            return None, f"manifest predates reuse support (missing {key})"
        if man[key] != current[key]:
            return None, f"{key} changed ({man[key]} -> {current[key]})"

    # An affine-only run's "syn" transforms hold no SyN warp, so never reuse
    # across modes. Manifests from before the option always ran SyN.
    saved_affine_only = bool(man.get("AFFINE_ONLY", False))
    if saved_affine_only != bool(getattr(config, "affine_only", False)):
        return None, (f"affine_only changed ({saved_affine_only} -> "
                      f"{bool(config.affine_only)})")

    saved_orient = man.get("h_e_orientation", {})
    if (saved_orient.get("rot90_k"), saved_orient.get("fliplr")) != (
        config.he_rot90_k, config.he_fliplr
    ):
        return None, (
            f"orientation changed ({saved_orient} -> "
            f"{{'rot90_k': {config.he_rot90_k}, 'fliplr': {config.he_fliplr}}})"
        )

    saved_canvas = man.get("work_canvas_shape_HxW")
    if list(saved_canvas or []) != list(canvas_shape):
        return None, f"canvas shape changed ({saved_canvas} -> {list(canvas_shape)})"

    tdict = man.get("ants_transforms") or {}
    if not tdict.get("syn_fwd"):
        return None, "manifest records no SyN forward transform"
    missing = [p for group in tdict.values() for p in group if not Path(p).exists()]
    if missing:
        return None, f"{len(missing)} transform file(s) missing from disk"

    try:
        return load_transforms(tdict), "ok"
    except Exception as e:
        return None, f"could not load transforms ({e})"


def _mean_cell_diameter(config, platform: str, meta, stats: Optional[LabelStats]):
    """``(diameter_um, source)`` for the centroid-distance criterion.

    A configured value wins. Otherwise a whole-cell label raster (CosMx, or
    Xenium with cell boundaries) gives it directly; a nucleus raster does not,
    so Xenium falls back to its metadata's ``cell_area``.
    """
    configured = getattr(config, "mean_cell_diameter_um", None)
    if configured:
        return float(configured), "configured"
    whole_cell = platform == "cosmx" or getattr(config, "xenium_boundaries", "nucleus") == "cell"
    if whole_cell and stats is not None and stats.n:
        return stats.mean_equivalent_diameter_um(config.work_mpp), "whole-cell label raster"
    if meta is not None and "cell_area" in getattr(meta, "columns", ()):
        area = pd.to_numeric(meta["cell_area"], errors="coerce")
        area = area[area > 0]
        if len(area):
            return float(np.mean(2.0 * np.sqrt(area / np.pi))), "metadata cell_area"
    return None, "unavailable"


def _low_metadata_match_message(pct_hit: float, n_meta: int, n_decoded: int) -> str:
    """Why few matched nuclei carry metadata, likeliest cause first.

    A QC-filtered metadata table is the usual answer: the platform drops cells
    on counts or area, and those cells stay in the segmentation raster (so
    nuclei still land on them) while having no metadata row. The join rate then
    tracks the QC pass rate. A wrong slide number produces no matches at all,
    which join_metadata refuses outright, so it is the second explanation here,
    not the first.
    """
    return (
        f"only {pct_hit:.1f}% of matched nuclei carry metadata "
        f"({n_meta:,} metadata rows for {n_decoded:,} matched nuclei). Check "
        "this against your QC filtering rate first: cells the platform's QC "
        "removed stay in the segmentation raster but have no metadata row, so "
        "this rate tracks the share of cells that passed QC. If the metadata "
        "was not filtered, check that config.slide_id matches the metadata's "
        "slide numbering and that slide_tissue_name scopes the table to this run."
    )


def _report_matching(prog, m, offsets, dist, diameter_source: str) -> None:
    """Print the protocol's Table 4 quantities next to their expected values."""
    prog.info("Matching over the capture footprint (compare with Table 4):")
    prog.info(f"  nuclei in footprint : {m.n_nuclei_in_footprint:,}/{m.n_nuclei_total:,} "
              f"({100 * m.frac_nuclei_in_footprint:.1f}%)")
    prog.info(f"  nuclei matched      : {m.pct_matched:.1f}% (all nuclei {m.pct_matched_all:.1f}%)")
    prog.info(f"  nuclei matched 1:1  : {m.pct_1to1:.1f}% (all nuclei {m.pct_1to1_all:.1f}%)"
              "   expected > 80%")
    if m.n_cells:
        prog.info(f"  cells with 1 nucleus: {m.pct_cells_1to1:.1f}% of {m.n_cells:,} cells; "
                  f"ceiling {m.pct_cells_ceiling:.1f}% -> {m.pct_of_ceiling:.0f}% of ceiling"
                  "   expected >= 80% of ceiling")
    if dist.n_pairs:
        target = ("platform nucleus centroids" if dist.reference == "nucleus" else
                  "platform whole-cell centroids, which overstates nucleus-to-nucleus")
        prog.info(f"  centroid distance   : median {dist.median_um:.2f} um "
                  f"(IQR {dist.q25_um:.2f}-{dist.q75_um:.2f}), {dist.n_pairs:,} 1:1 pairs, "
                  f"to {target}")
        if dist.threshold_um is not None:
            prog.info(f"                        {100 * dist.frac_within_threshold:.1f}% within "
                      f"{dist.threshold_um:.1f} um (half the mean cell diameter, from "
                      f"{diameter_source})   expected > 99%")
        else:
            prog.info("                        mean cell diameter unknown: set "
                      "mean_cell_diameter_um to evaluate the criterion")
    series = ", ".join(
        f"{r.offset_um:g} um {r.pct_1to1:.1f}%"
        + (f"/{r.pct_cells_1to1:.1f}%" if pd.notna(r.pct_cells_1to1) else "")
        for r in offsets.itertuples()
    )
    prog.info(f"  induced offset, 1:1 nuclei/cells: {series}   expected: substantial fall by 10 um")


def run_pipeline(
    config: RegistrationConfig,
    *,
    save_overlays: bool = True,
    overlay_stages: Optional[Sequence[str]] = None,
    save_canvases: bool = True,
    canvases_only: bool = False,
    show_plots: bool = True,
    fovs_to_show: Optional[List[int]] = None,
    verbose: bool = False,
) -> PipelineArtifacts:
    """Run the full registration + matching pipeline end to end.

    Both downstream join steps are optional:

    * If no nucleus source is configured (no ``config.hovernext`` or
      ``config.hovernext_dir``, and no ``config.points_path`` when
      ``annotation_source="points"``), the pipeline still performs registration and
      saves transforms/overlays/manifest, then returns with ``final=None``. The
      deliverable is then the H&E registered to the platform's nuclear stain;
      segmentation can be added later and warped through the saved transforms.
    * Without platform metadata (no ``meta_path`` for CosMx, no
      ``cells.csv.gz`` for Xenium) the join is skipped; the matched table still
      carries a decoded ``cell_ID`` for every nucleus.

    With nuclei, the run also scores the matching over the capture footprint --
    the protocol's Table 4 quantities: nucleus-side 1:1 rate, cell-side rate
    against its ceiling, centroid distance, and the induced-offset response --
    prints them, and records them in ``pipeline_manifest.json`` under
    ``matching_quality``.
    """
    # Fail before any loading if the H&E pixel size was never set: it has no
    # default, and every coordinate downstream depends on it.
    _ = config.he_full_mpp
    n_steps = 12 + sum((
        config.sample_token is not None,
        bool(config.drop_fovs),
        config.he_crop is not None,
        config.platform == "cosmx",          # per-FOV alignment panels
    ))
    prog = Progress(total_steps=n_steps, enabled=verbose)
    out_dir = config.ensure_out_dir()
    prog.info(f"Output directory: {out_dir}")

    # 0. CosMx stitching (OPTIONAL) -> resolve dna/labels zarr paths.
    # Xenium needs no stitching: its morphology image and polygons already live
    # in one whole-slide coordinate frame.
    dna_zarr = labels_zarr = None
    if config.platform == "cosmx":
        dna_zarr, labels_zarr = _resolve_cosmx_zarrs(config, verbose=verbose)

    # 1. Platform imagery: DNA/DAPI + segmentation labels at work_mpp.
    #    For Xenium the label raster is built here by rasterizing polygons.
    _load_desc = {
        "cosmx": "Loading CosMx DNA + stitched labels",
        "xenium": f"Loading Xenium DAPI + rasterizing {config.xenium_boundaries} boundaries",
    }[config.platform]
    with prog.timed(_load_desc):
        st = load_platform(
            config, dna_zarr=dna_zarr, labels_zarr=labels_zarr, verbose=verbose
        )
        prog.info(
            f"{st.platform} level {st.level_used} (src mpp {st.src_mpp:.4f}); "
            f"DNA {st.dna.shape}, labels {st.labels.shape}, "
            f"{st.n_cells} cells"
        )

    # 1b. Per-sample FOV masking (OPTIONAL): restrict DNA + labels to one
    # sample's FOVs (other samples' pixels zeroed, full frame kept), so a
    # two-sample slide can be registered one sample at a time and partial-H&E
    # coverage doesn't drag the registration across the whole slide.
    cosmx_dna, cosmx_labels = st.dna, st.labels
    # The run's slide, used to scope a pooled metadata table at the join below.
    slide_name = config.slide_tissue_name
    if config.sample_token is not None:
        with prog.timed(f"Masking CosMx to sample {config.sample_token}"):
            from .sample_mask import (
                fovs_for_sample, mask_cosmx_to_fovs, resolve_slide_tissue_name,
            )

            if config.meta_path is None:
                raise ValueError(
                    "sample_token is set but meta_path is None; the FOV lookup "
                    "needs the metadata CSV."
                )
            meta_full = pd.read_csv(config.meta_path)
            if slide_name is None:
                slide_name = resolve_slide_tissue_name(meta_full, config.sample_token)
                prog.info(f"Auto-derived slide: {slide_name}")
            fovs = fovs_for_sample(meta_full, config.sample_token, slide_name)
            if not fovs:
                raise ValueError(
                    f"No FOVs found for sample '{config.sample_token}' "
                    f"(slide={slide_name}). Check the sample/slide names."
                )
            sm = mask_cosmx_to_fovs(
                st.dna, st.labels, fovs,
                crop_to_bbox=False,
            )
            cosmx_dna, cosmx_labels = sm.dna, sm.labels
            prog.info(
                f"Kept {len(fovs)} FOVs, {sm.n_cells_kept} cells; "
                f"masked DNA {cosmx_dna.shape} (other-sample pixels zeroed, "
                f"full frame preserved)"
            )

    # 1b. Drop FOVs absent from the H&E (missing-tissue fix). Done after sample
    # masking so it applies whether or not the slide was masked. Full frame kept.
    if config.drop_fovs:
        with prog.timed(f"Dropping {len(config.drop_fovs)} FOV(s) from CosMx DNA"):
            from .sample_mask import drop_fovs_from_cosmx
            dm = drop_fovs_from_cosmx(cosmx_dna, cosmx_labels, config.drop_fovs)
            cosmx_dna, cosmx_labels = dm.dna, dm.labels
            prog.info(
                f"Dropped FOVs {sorted(set(int(f) for f in config.drop_fovs))}; "
                f"{dm.n_cells_kept} cells remain (full frame preserved)"
            )

    # 2. H&E imagery
    with prog.timed("Loading H&E pyramid + extracting hematoxylin"):
        he = load_he(
            config.he_pyramid, config.he_full_mpp, config.he_pyramid_downsample,
            config.work_mpp, rot90_k=config.he_rot90_k, fliplr=config.he_fliplr,
        )
        if getattr(he, "rgb_is_preview", False):
            prog.info(
                "Large single-level H&E: RGB downsampled to working resolution "
                "before stain deconvolution to bound memory"
            )
        prog.info(
            f"H&E level {he.level_used} (src mpp {he.src_mpp:.4f}); "
            f"hematoxylin {he.hematoxylin.shape}"
        )

    # 1c. Crop the H&E (moving image) to remove a background-stain region
    # (background-junk fix). We crop the hematoxylin AND the oriented RGB, and
    # record the (row0, col0) origin so the nuclei centroids -- which are mapped
    # into this same moving frame later -- are shifted by the same offset,
    # keeping the transform and the points in one consistent frame.
    he_crop_offset = (0, 0)
    he_oriented_shape_precrop = None
    if config.he_crop is not None:
        r0, r1, c0, c1 = (int(v) for v in config.he_crop)
        with prog.timed(f"Cropping H&E (moving) to rows {r0}:{r1}, cols {c0}:{c1}"):
            # authoritative level shape, which is NOT rgb_oriented.shape when
            # rgb_oriented is a memory-saving preview of a huge level
            he_oriented_shape_precrop = getattr(he, "oriented_shape", None) or (
                he.rgb_oriented.shape if getattr(he, "rgb_oriented", None) is not None
                else he.hematoxylin.shape
            )
            he.hematoxylin = he.hematoxylin[r0:r1, c0:c1]
            if getattr(he, "rgb_oriented", None) is not None:
                he.rgb_oriented = he.rgb_oriented[r0:r1, c0:c1]
            he_crop_offset = (r0, c0)
            prog.info(
                f"H&E cropped to {he.hematoxylin.shape} "
                f"(origin offset row={r0}, col={c0})"
            )

    with prog.timed("Padding all modalities to a common canvas"):
        dna_work, h_work, labels_work, canvas_shape = pad_to_common_canvas(
            cosmx_dna, he.hematoxylin, cosmx_labels
        )
        prog.info(f"Canvas {canvas_shape[0]} x {canvas_shape[1]}")

        # Protocol step 15: which way any tissue mismatch runs. Near 1 when the
        # whole section was imaged and little was lost; above 1 when only part
        # was profiled (harmless); well below ~0.6 when the H&E lost tissue the
        # instrument imaged (harmful: Troubleshooting 7).
        coverage_ratio = None
        try:
            coverage_ratio = round(float(he_coverage_ratio(cosmx_dna, he.hematoxylin)), 3)
            prog.info(f"H&E tissue area / nuclear stain tissue area: {coverage_ratio:.2f}")
            if coverage_ratio < 0.6:
                prog.info("WARNING: the H&E is missing tissue the instrument imaged; "
                          "a large absent region can defeat the rigid stage "
                          "(Troubleshooting 7)")
        except Exception as _e:
            prog.info(f"(tissue-area ratio not computed: {_e})")

    # Persist the two working canvases. They are the exact arrays ANTs sees --
    # the fixed DNA/DAPI and the UNWARPED hematoxylin -- and are needed for
    # landmark annotation (target registration error). They cannot be recovered
    # from the overlay TIFFs, whose red channel is the *warped* hematoxylin.
    if save_canvases:
        try:
            _cdir = save_work_canvases(
                out_dir, dna_work, h_work,
                work_mpp=config.work_mpp,
            )
            prog.info(f"Saved working canvases to {_cdir}")
        except Exception as _e:
            prog.info(f"(working canvases not saved: {_e})")

    if canvases_only:
        # Stop here: the canvases are built from image loading + padding alone,
        # so nothing below is needed to produce them. Registration is skipped
        # entirely rather than reused, which matters for runs whose manifest
        # predates reuse support and would otherwise re-register from scratch.
        prog.info("canvases_only=True -- stopping before registration")
        return PipelineArtifacts(
            config=config, platform_inputs=st, he=he,
            dna_work=dna_work, h_work=h_work, labels_work=labels_work,
            canvas_shape=canvas_shape, registration=None,
            final=None, manifest={},
        )

    # Orientation QC PNG is always written (cheap, and essential for diagnosing
    # mis-registration); show=... only controls inline display.
    prog.info("Saving orientation check PNG (DNA vs oriented H&E)")
    plot_orientation_check(
        dna_work, he.rgb_oriented,
        out_path=out_dir / "qc_orientation.png", show=show_plots,
    )

    # Which stages get a full-resolution TIFF. These are large -- a 200 MP
    # canvas is ~0.6 GB each, four stages ~2.5 GB per sample -- so allow
    # asking for only the ones actually inspected. None means all four.
    _want = (None if overlay_stages is None
             else {s.strip().lower() for s in overlay_stages})

    def _overlay_wanted(stage: str) -> bool:
        return save_overlays and (_want is None or stage.lower() in _want)

    if _overlay_wanted("pre"):
        save_three_channel_tiff(out_dir / "overlay_PRE.tif", dna_work, h_work, labels_work)
        prog.info("Saved overlay_PRE.tif")

    # 3. registration
    # Always compute warped images so registration QC PNGs can be saved.
    need_warped = True

    # Say up front whether this canvas is likely to fit. SyN can run for an
    # hour before the OS kills antsRegistration, and the error that surfaces
    # ("code 1") says nothing about why, so the warning is worth more here than
    # after the fact.
    # (not when SyN is disabled: the estimate is for SyN)
    if not config.affine_only:
        from .registration import estimate_syn_memory_gb, recommend_work_mpp
        _need_gb = estimate_syn_memory_gb(canvas_shape)
        _rec = recommend_work_mpp(canvas_shape, config.work_mpp)
        _mp = canvas_shape[0] * canvas_shape[1] / 1e6
        if _rec > config.work_mpp:
            _dna_mp = dna_work.shape[0] * dna_work.shape[1] / 1e6
            prog.info(
                f"WARNING: {_mp:.0f} MP canvas needs roughly {_need_gb:.0f} GB for "
                f"SyN and may be killed for memory."
            )
            prog.info(
                f"         Only {_dna_mp / _mp:.0%} of it is CosMx; the rest is "
                f"padding around the imaged region."
            )
            prog.info(
                f"         Consider work_mpp={_rec} (~{_need_gb * (config.work_mpp / _rec) ** 2:.0f} GB), "
                f"or he_crop / use_tissue_mask=True to trim the canvas."
            )
        elif verbose:
            prog.info(f"canvas {_mp:.0f} MP, SyN needs roughly {_need_gb:.0f} GB")

    _t_start = time.perf_counter()
    _cascade = ("Rigid -> Affine; SyN disabled" if config.affine_only
                else "Rigid -> Affine -> SyN")
    with prog.timed(f"Registering hematoxylin -> DNA ({_cascade})"):
        if config.affine_only:
            prog.info("affine_only=True: the affine result is used, and saved, "
                      "as the 'syn' stage")
        if config.use_tissue_mask:
            prog.info("Mask-constrained registration ON (metric limited to tissue)")
        if config.initial_align == "com":
            prog.info("Rigid seeded by a translation-only cross-correlation of the tissue masks")

        # Save each stage's overlay PNG (and TIFF) the moment that stage
        # finishes, so the rigid overlay is on disk before affine/SyN even run.
        def _on_stage(stage: str, warped):
            try:
                plot_registration_stage(
                    dna_work, warped, stage.upper(),
                    out_path=out_dir / f"qc_overlay_{stage}.png", show=show_plots,
                )
                if _overlay_wanted(stage):
                    save_three_channel_tiff(
                        out_dir / f"overlay_{stage.upper()}.tif",
                        dna_work, warped, labels_work,
                    )
                    prog.info(f"Saved qc_overlay_{stage}.png + overlay_{stage.upper()}.tif")
                else:
                    prog.info(f"Saved qc_overlay_{stage}.png")
            except Exception as e:
                prog.info(f"Could not save {stage} overlay: {e}")

        reg = None
        if config.reuse_transforms:
            reg, why = _reusable_transforms(out_dir, config, canvas_shape)
            if reg is None:
                prog.info(f"Not reusing saved transforms: {why}")
            else:
                prog.info("Reusing saved transforms from a previous run "
                          "(skipping ANTs registration)")
                try:
                    # Re-warp every stage, not only SyN: the stage scores and
                    # overlays are rewritten below, and a SyN-only set would
                    # replace the rigid and affine records.
                    reg.warped = {}
                    for _stage in ("rigid", "affine", "syn"):
                        _tl = getattr(reg, f"{_stage}_fwd")
                        if _tl:
                            reg.warped[_stage] = warp_image(
                                h_work, dna_work, _tl, config.work_mpp)
                            _on_stage(_stage, reg.warped[_stage])
                except Exception as e:
                    prog.info(f"Could not re-apply saved transforms ({e}); "
                              "falling back to full registration")
                    reg = None

        if reg is None:
            reg = register(
                dna_work, h_work, config.work_mpp,
                use_tissue_mask=config.use_tissue_mask,
                initial_align=config.initial_align,
                affine_only=config.affine_only,
                return_warped=need_warped, on_stage=_on_stage, verbose=verbose,
            )

    # ---- registration-quality metrics (image-level, no segmentation needed) --
    align_scores = {}
    try:
        from .alignment_qc import score_alignment
        for _stage in ("rigid", "affine", "syn"):
            if _stage in reg.warped:
                align_scores[_stage] = score_alignment(
                    dna_work, reg.warped[_stage], report_dice=config.report_dice
                ).to_dict()
        if align_scores:
            # NOTE: `manifest` does not exist yet -- it is created in the
            # "Saving transforms + manifest" step below. Attaching here raised
            # UnboundLocalError, which the except swallowed, so the metrics were
            # silently lost on every run. Merged in after write_manifest.
            syn = align_scores.get("syn", {})
            if syn:
                _stage_name = ("final stage = affine; SyN disabled"
                               if config.affine_only else "SyN")
                _dice = (f"Dice {syn['dice']:.3f}, " if syn.get("dice") is not None
                         else "")
                _note = ("" if syn.get("dice") is not None else
                         " (Dice not reported: report_dice=False, for partial "
                         "capture or extra H&E tissue)")
                prog.info(
                    f"Alignment ({_stage_name}): {_dice}"
                    f"NMI {syn['nmi']:.3f}, edge r {syn['edge_correlation']:.3f}{_note}"
                )
            import json as _json
            with open(out_dir / "alignment_quality.json", "w") as _f:
                _json.dump(align_scores, _f, indent=2)
    except Exception as _e:
        prog.info(f"(alignment metrics skipped: {_e})")

    if "syn" in reg.warped:
        try:
            pdf_path = save_random_patches_pdf(
                dna_work, reg.warped["syn"],
                out_dir / "qc_random_patches.pdf",
                n=6, patch_um=512.0, work_mpp=config.work_mpp, seed=0,
            )
            if pdf_path is not None:
                prog.info("Saved qc_random_patches.pdf (6 random 512 um tissue "
                          "patches: the primary visual check)")
        except Exception as e:
            prog.info(f"Could not save the random-patch PDF: {e}")

    # One census of the label raster, reused for the FOV panels, the cell count
    # and the centroid distance: a pass over a whole-slide raster is not free.
    lab_stats = None
    if "syn" in reg.warped and st.has_fov:
        with prog.timed("Plotting per-FOV alignment panels"):
            try:
                lab_stats = label_stats(labels_work)
                fovs = (fovs_to_show if fovs_to_show is not None
                        else _default_fovs(lab_stats.ids))
                if fovs:
                    plot_fov_panels(
                        dna_work, reg.warped["syn"], labels_work,
                        fovs_to_show=fovs,
                        label_to_fov=build_label_to_fov(lab_stats.ids),
                        out_path=out_dir / "qc_fov_panels.png", show=show_plots,
                    )
                    prog.info(f"Saved qc_fov_panels.png (FOVs {fovs})")
            except Exception as e:
                prog.info(f"(per-FOV panels skipped: {e})")

    with prog.timed("Saving transforms + manifest"):
        saved_transforms = save_transforms(reg, out_dir)
        manifest = write_manifest(
            config, st, he, canvas_shape, saved_transforms,
            path=out_dir / "pipeline_manifest.json",
        )
        if align_scores:
            manifest["alignment_quality"] = align_scores
        if coverage_ratio is not None:
            manifest["tissue_coverage_ratio"] = coverage_ratio
        with open(out_dir / "pipeline_manifest.json", "w") as _f:
            json.dump(manifest, _f, indent=2)

    # 4. Nucleus annotation (OPTIONAL): Hover-Next or a points table
    _src = getattr(config, "annotation_source", "hovernext")
    _have_source = (
        (_src == "hovernext" and (config.hovernext is not None
                                  or config.hovernext_dir is not None))
        or (_src == "points" and getattr(config, "points_path", None) is not None)
    )
    if not _have_source:
        prog.step("No annotation source configured -> stopping after registration")
        prog.info(
            "Transforms saved; supply a Hover-Next source or `points_path` "
            f"to match nuclei to {st.platform} cells in a later run."
        )
        return PipelineArtifacts(
            config=config, platform_inputs=st, he=he,
            dna_work=dna_work, h_work=h_work, labels_work=labels_work,
            canvas_shape=canvas_shape, registration=reg,
            final=None, manifest=manifest,
        )

    with prog.timed(f"Resolving + loading {_src} segmentation"):
        from .nuclei import load_nuclei
        if _src == "hovernext":
            config._resolved_hovernext_dir = _resolve_hovernext_dir(config, verbose=verbose)
        hovernext = load_nuclei(config, verbose=verbose)
        prog.info(f"{len(hovernext)} nuclei across "
                  f"{hovernext['hovernext_class'].nunique()} class(es)")

        # Record which segmentation produced these labels. Without this, a
        # matched CSV is ambiguous about whose class vocabulary its
        # `nucleus_class` column speaks -- Lizard's 'epithelial' and PanNuke's
        # 'epithelial' are different things.
        prov = {
            "annotation_source": _src,
            "n_nuclei": int(len(hovernext)),
            "classes": sorted(hovernext["hovernext_class"].astype(str).unique()),
        }
        if _src == "hovernext":
            from .hovernext import describe_output
            hn_dir = getattr(config, "_resolved_hovernext_dir", None)
            if hn_dir is not None:
                prov.update(describe_output(hn_dir))
            if config.hovernext is not None:
                prov["checkpoint"] = config.hovernext.checkpoint
                prov["tta"] = config.hovernext.tta
            prov["class_files_discovered"] = (
                getattr(config, "hn_class_files", None) is None
            )
        elif _src == "points":
            prov["points_path"] = str(getattr(config, "points_path", ""))
            prov["points_columns"] = {
                "x": getattr(config, "points_x_col", "x"),
                "y": getattr(config, "points_y_col", "y"),
                "class": getattr(config, "points_class_col", None),
                "id": getattr(config, "points_id_col", None),
            }
        manifest["nuclei_source"] = prov
        with open(out_dir / "pipeline_manifest.json", "w") as _f:
            json.dump(manifest, _f, indent=2)
        if prov.get("taxonomy") == "unknown":
            prog.info(
                "class names match no known taxonomy (lizard/pannuke) -- fine "
                "for matching, but check any QC keyed on class names"
            )

    # 5. warp centroids into the platform's working-pixel frame
    with prog.timed(f"Warping nuclei centroids into the {st.platform} frame"):
        hn_x_raw = hovernext["x"].values.astype(np.float64)
        hn_y_raw = hovernext["y"].values.astype(np.float64)
        orient_shape = (
            he_oriented_shape_precrop
            or getattr(he, "oriented_shape", None)
            or he.rgb_oriented.shape
        )
        hn_x_moving, hn_y_moving = orient_points_to_moving(
            hn_x_raw, hn_y_raw,
            orient_shape, config.he_pyramid_downsample, he.level_used,
            config.he_full_mpp, config.work_mpp,
            rot90_k=config.he_rot90_k, fliplr=config.he_fliplr,
        )
        # If the H&E was cropped before registration, the moving frame's origin
        # moved; shift the centroids by the same (row, col) offset so they stay
        # aligned with the transform that was computed in the cropped frame.
        if he_crop_offset != (0, 0):
            r0, c0 = he_crop_offset
            hn_x_moving = hn_x_moving - c0
            hn_y_moving = hn_y_moving - r0
        # NOTE: the translation seed is composed INTO the rigid forward transform
        # (reg.syn_fwd already carries it), so centroids must NOT be shifted by
        # the seed here -- doing so would double-count and produce a consistent
        # whole-slide offset. The transform chain is the single source of truth.
        # Protocol step 33: always written; the numbers back up the picture.
        frame_chk = None
        try:
            plot_centroids_over_tissue(
                h_work, hn_x_moving, hn_y_moving,
                out_path=out_dir / "qc_centroids_on_tissue.png", show=show_plots,
            )
            frame_chk = check_centroid_frame(h_work, hn_x_moving, hn_y_moving,
                                             warn=not verbose)
            prog.info(
                f"Centroids on H&E tissue: {100 * frame_chk.frac_on_tissue:.1f}%; "
                f"extent vs tissue extent {frame_chk.extent_ratio_x:.2f} x "
                f"{frame_chk.extent_ratio_y:.2f}"
            )
            if frame_chk.suspicious:
                prog.info(f"WARNING: {frame_chk.message} (Troubleshooting 10)")
        except Exception as e:
            prog.info(f"(centroid frame check skipped: {e})")
        warped = warp_centroids(
            hovernext, hn_x_moving, hn_y_moving, hn_x_raw, hn_y_raw,
            moving_shape=h_work.shape, fixed_img=dna_work, moving_img=h_work,
            transformlist=reg.syn_fwd, work_mpp=config.work_mpp,
        )
        prog.info(
            f"{warped.n_recovered}/{warped.n_input} nuclei recovered after warp "
            f"({warped.n_in_bounds} in bounds)"
        )
        # Recovery (step 34) and nucleus density (step 30), recorded so a run
        # can be compared against the reference. Density counts the in-bounds
        # nuclei, which is every nucleus unless the H&E was cropped.
        area_mm2 = (frame_chk.tissue_area_px * config.work_mpp ** 2 / 1e6
                    if frame_chk is not None and frame_chk.tissue_area_px else None)
        manifest["nuclei_summary"] = {
            "n_detected": int(warped.n_input),
            "n_in_bounds": int(warped.n_in_bounds),
            "n_recovered": int(warped.n_recovered),
            "pct_recovered_of_in_bounds": round(
                100.0 * warped.n_recovered / max(warped.n_in_bounds, 1), 2),
            "he_tissue_area_mm2": round(area_mm2, 4) if area_mm2 else None,
            "nuclei_per_mm2_of_he_tissue": (
                round(warped.n_in_bounds / area_mm2, 1) if area_mm2 else None),
        }
        if area_mm2:
            prog.info(f"{warped.n_in_bounds / area_mm2:,.0f} nuclei per mm^2 of H&E "
                      f"tissue ({area_mm2:.2f} mm^2)")
        with open(out_dir / "pipeline_manifest.json", "w") as _f:
            json.dump(manifest, _f, indent=2)

    # 6. read labels + decode cell_IDs
    with prog.timed("Reading labels + decoding cell_IDs"):
        df = read_labvals(warped.df, labels_work)
        df = decode_cell_ids(df, st.decoder)
        n_hit = int((df["labVal"] > 0).sum())
        prog.info(
            f"{n_hit}/{len(df)} nuclei landed on a {st.platform} cell "
            f"({100 * n_hit / max(len(df), 1):.1f}%: raw, over all nuclei; the "
            "footprint rates below are the ones to report)"
        )

    # 7. join the platform's per-cell metadata (OPTIONAL)
    meta = load_platform_metadata(config, slide_tissue_name=slide_name)
    if meta is not None:
        with prog.timed(f"Joining {st.platform} cell metadata"):
            if slide_name is not None:
                prog.info(f"metadata scoped to slide {slide_name!r}: {len(meta)} rows")
            master = join_metadata(df, meta, columns=meta_columns_for(st.platform))
            # Count cells that actually found a metadata row. Counting decoded
            # cell_IDs instead would report a healthy number for a join that
            # matched nothing.
            decoded = df["cell_ID"].dropna() if "cell_ID" in df.columns else pd.Series(dtype=object)
            meta_ids = set(meta["cell_ID"].dropna()) if "cell_ID" in meta.columns else set()
            n_hit = int(decoded.isin(meta_ids).sum())
            pct_hit = 100.0 * n_hit / max(len(decoded), 1)
            prog.info(f"{n_hit}/{len(decoded)} matched nuclei carry metadata "
                      f"({pct_hit:.1f}%) from {len(meta)} rows")
            if len(decoded) and pct_hit < 50:
                _msg = _low_metadata_match_message(pct_hit, len(meta), len(decoded))
                # prog.info is silent unless verbose, so warn when it is off
                if verbose:
                    prog.info(f"WARNING: {_msg}")
                else:
                    warnings.warn(_msg, stacklevel=2)
            manifest["metadata_join"] = {
                "n_meta_rows": int(len(meta)),
                "slide_tissue_name": slide_name,
                "n_cells_with_metadata": n_hit,
                "pct_matched_nuclei_with_metadata": round(pct_hit, 2),
            }
            with open(out_dir / "pipeline_manifest.json", "w") as _f:
                json.dump(manifest, _f, indent=2)
            if "predicted_celltype" in master.columns:
                n_ct = int(master["predicted_celltype"].notna().sum())
                prog.info(f"{n_ct} nuclei carry a cell type")
    else:
        prog.step(f"No {st.platform} metadata -> skipping metadata join")
        if config.meta_path is not None:
            prog.info(f"meta_path not found: {config.meta_path}")
        elif config.platform == "xenium":
            prog.info("(no cells.csv.gz found in xenium_dir)")
        master = df

    # 8. build + save final dataframe
    with prog.timed("Building + saving final dataframe"):
        final = build_final_dataframe(master)
        stem = f"nuclei_to_{st.platform}_matched"
        if getattr(config, "tag_outputs_with_source", False):
            tag = _src
            if _src == "hovernext" and config.hovernext is not None:
                tag = f"{_src}-{config.hovernext.checkpoint_slug}"
            stem = f"{stem}__{tag}"
        csv_path = out_dir / f"{stem}.csv"
        final.to_csv(csv_path, index=False)
        prog.info(f"Saved {csv_path}")
        try:
            final.to_parquet(out_dir / f"{stem}.parquet")
            prog.info(f"Saved {stem}.parquet")
        except Exception:  # parquet engine optional
            prog.info("(parquet engine unavailable; skipped .parquet)")

    # 9. Matching quality over the capture footprint (protocol steps 40-45):
    # the Table 4 quantities, printed and recorded in the manifest.
    footprint = None
    matching_quality = None
    n_cells = None
    with prog.timed("Scoring the matching over the capture footprint"):
        try:
            if lab_stats is None:
                lab_stats = label_stats(labels_work)
            n_cells = lab_stats.n
            footprint = capture_footprint(dna_work, close_radius=15, fill=True)
            m = match_metrics_in_footprint(final, footprint, n_cells=n_cells)
            offsets = induced_offset_response(
                warped.df, labels_work, st.decoder, footprint, config.work_mpp,
                n_cells=n_cells,
            )
            diameter, diameter_source = _mean_cell_diameter(
                config, st.platform, meta, lab_stats)
            reference = ("nucleus" if st.platform == "xenium"
                         and config.xenium_boundaries == "nucleus" else "cell")
            dist = centroid_distance(
                final, footprint, work_mpp=config.work_mpp, stats=lab_stats,
                mean_cell_diameter_um=diameter, reference=reference,
            )
            matching_quality = {
                "footprint_frac_of_canvas": round(float(footprint.mean()), 4),
                **m.to_dict(),
                "induced_offset": offsets.to_dict(orient="records"),
                "centroid_distance": {**dist.to_dict(),
                                      "mean_cell_diameter_source": diameter_source},
                "centroid_frame_check": (frame_chk.to_dict()
                                         if frame_chk is not None else None),
            }
            manifest["matching_quality"] = matching_quality
            with open(out_dir / "pipeline_manifest.json", "w") as _f:
                json.dump(manifest, _f, indent=2)
            _report_matching(prog, m, offsets, dist, diameter_source)
        except Exception as e:
            prog.info(f"(matching quality not computed: {e})")

    # 10. QC tables: cell composition, class-vs-cell-type, per-sample split
    with prog.timed("Writing QC tables"):
        try:
            comp = per_cell_composition(final)
            comp.to_csv(out_dir / f"qc_{st.platform}_cell_composition.csv", index=False)
            # The working raster's count: sample-masked where applicable,
            # unlike st.n_cells, which counts the whole slide.
            n_total = n_cells if n_cells is not None else st.n_cells
            prog.info(
                f"{len(comp)}/{n_total} {st.platform} cells received >=1 nucleus "
                f"({100 * len(comp) / max(n_total, 1):.1f}%)"
            )
        except Exception as e:
            prog.info(f"(composition summary skipped: {e})")

        try:
            ct = hn_vs_celltype_crosstab(final)
            if ct is not None:
                ct.to_csv(out_dir / "qc_class_vs_celltype_crosstab.csv")
                prog.info("Saved qc_class_vs_celltype_crosstab.csv")
            else:
                prog.info("(no predicted_celltype column -> no class-vs-cell-type crosstab)")
        except Exception as e:
            prog.info(f"(crosstab skipped: {e})")

        if st.has_fov and meta is not None and "sample" in meta.columns:
            try:
                summ = per_sample_match_summary(
                    final, meta,
                    labels=lab_stats.ids if lab_stats is not None else labels_work,
                )
                summ.to_csv(out_dir / "qc_per_sample_match_summary.csv", index=False)
                for _, r in summ.iterrows():
                    prog.info(
                        f"sample {r['sample']}: "
                        f"{r['pct_with_any_HN']:.1f}% cells matched, "
                        f"{r['total_cosmx_cells']} cells total"
                    )
            except Exception as e:
                prog.info(f"(per-sample summary skipped: {e})")
        elif st.has_fov:
            prog.info("No 'sample' column in metadata -> skipping per-sample split")

    manifest["run_seconds"] = round(time.perf_counter() - _t_start, 1)
    with open(out_dir / "pipeline_manifest.json", "w") as _f:
        json.dump(manifest, _f, indent=2)
    prog.info(f"Done in {manifest['run_seconds'] / 60:.1f} min. Final dataframe: "
              f"{final.shape[0]} rows x {final.shape[1]} cols")
    return PipelineArtifacts(
        config=config, platform_inputs=st, he=he,
        dna_work=dna_work, h_work=h_work, labels_work=labels_work,
        canvas_shape=canvas_shape, registration=reg,
        final=final, manifest=manifest,
        footprint=footprint, matching_quality=matching_quality,
    )

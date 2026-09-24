"""SHARP -- single-cell H&E alignment with RNA profiles.

Registers the hematoxylin channel of a post-assay H&E onto the nuclear stain of
an imaging-based spatial transcriptomics run (Bruker CosMx or 10x Genomics
Xenium) without landmarks, then assigns each H&E-detected nucleus to the
platform cell whose segmentation contains it.

The top level holds exactly the names the STAR Protocols text uses. Everything
else is importable from its own module (see the README's module map); asking
the top level for one of those names raises a :class:`MovedNameError` that
names the module to import it from.
"""

__version__ = "1.0.0"

from .config import (
    RegistrationConfig,
    PixelSizes,
)
from .io_images import (
    load_he,
    pad_to_common_canvas,
    read_he_pixel_size_detail,
)
from .platforms import (
    PlatformInputs,
    load_platform,
    load_platform_metadata,
)
from .xenium import (
    read_experiment,
    resolve_pixel_size,
)
from .stitch import (
    StitchConfig,
    stitch_cosmx,
    find_stitch_executable,
    stitched_subpaths,
)
from .batch import run_batch
from .orient_picker import (
    launch_orientation_picker,
    orientation_grid,
)
from .sample_mask import (
    mask_cosmx_to_fovs,
    fovs_for_sample,
    he_coverage_ratio,
)
from .plots import (
    plot_orientation_check,
    plot_registration_stage,
    plot_centroids_over_tissue,
    plot_fov_panels,
    build_label_to_fov,
)
from .hovernext import (
    HoverNextConfig,
    get_hovernext_dir,
)
from .pipeline import (
    run_pipeline,
    write_manifest,
)
from .points import (
    load_hovernext,
    load_points,
    orient_points_to_moving,
    warp_centroids,
    read_labvals,
    decode_cell_ids,
    join_metadata,
    build_final_dataframe,
    meta_columns_for,
    check_centroid_frame,
)
from .alignment_qc import (
    score_alignment,
    capture_footprint,
    he_crop_bounds_from_run,
)
from .matching_qc import (
    match_metrics_in_footprint,
    induced_offset_response,
    centroid_distance,
    label_stats,
)
from .probe import (
    probe_he_file,
    probe_he_files,
    probe_report,
)
from .sweep import (
    run_he_sweep,
    discover_he_variants,
    compare_variants,
)
from .qc import (
    save_three_channel_tiff,
    save_work_canvases,
    per_cell_composition,
    per_cosmx_cell_composition,
    save_random_patches_pdf,
    save_random_fov_patches_pdf,
    per_sample_match_summary,
    hn_vs_celltype_crosstab,
)
from .registration import (
    register,
    save_transforms,
    estimate_syn_memory_gb,
    recommend_work_mpp,
)

__all__ = [
    "__version__",
    # config
    "RegistrationConfig",
    "PixelSizes",
    # io_images
    "load_he",
    "pad_to_common_canvas",
    "read_he_pixel_size_detail",
    # platforms
    "PlatformInputs",
    "load_platform",
    "load_platform_metadata",
    # xenium
    "read_experiment",
    "resolve_pixel_size",
    # stitch
    "StitchConfig",
    "stitch_cosmx",
    "find_stitch_executable",
    "stitched_subpaths",
    # batch
    "run_batch",
    # orient_picker
    "launch_orientation_picker",
    "orientation_grid",
    # sample_mask
    "mask_cosmx_to_fovs",
    "fovs_for_sample",
    "he_coverage_ratio",
    # plots
    "plot_orientation_check",
    "plot_registration_stage",
    "plot_centroids_over_tissue",
    "plot_fov_panels",
    "build_label_to_fov",
    # hovernext
    "HoverNextConfig",
    "get_hovernext_dir",
    # pipeline
    "run_pipeline",
    "write_manifest",
    # points
    "load_hovernext",
    "load_points",
    "orient_points_to_moving",
    "warp_centroids",
    "read_labvals",
    "decode_cell_ids",
    "join_metadata",
    "build_final_dataframe",
    "meta_columns_for",
    "check_centroid_frame",
    # alignment_qc
    "score_alignment",
    "capture_footprint",
    "he_crop_bounds_from_run",
    # matching_qc
    "match_metrics_in_footprint",
    "induced_offset_response",
    "centroid_distance",
    "label_stats",
    # probe
    "probe_he_file",
    "probe_he_files",
    "probe_report",
    # sweep
    "run_he_sweep",
    "discover_he_variants",
    "compare_variants",
    # qc
    "save_three_channel_tiff",
    "save_work_canvases",
    "per_cell_composition",
    "per_cosmx_cell_composition",
    "save_random_patches_pdf",
    "save_random_fov_patches_pdf",
    "per_sample_match_summary",
    "hn_vs_celltype_crosstab",
    # registration
    "register",
    "save_transforms",
    "estimate_syn_memory_gb",
    "recommend_work_mpp",
]

# --------------------------------------------------------------------------- #
# Names that live in a submodule rather than at the top level, and where.
# Asking the top level for one raises MovedNameError with the import line, so a
# moved name never just disappears.
# --------------------------------------------------------------------------- #
_MOVED = {
    "DEFAULT_HN_CLASS_FILES": ("config", "DEFAULT_HN_CLASS_FILES"),
    "HN_CLASSES_LIZARD": ("config", "HN_CLASSES_LIZARD"),
    "HN_CLASSES_PANNUKE": ("config", "HN_CLASSES_PANNUKE"),
    "KNOWN_HN_TAXONOMIES": ("config", "KNOWN_HN_TAXONOMIES"),
    "class_files_for_checkpoint": ("config", "class_files_for_checkpoint"),
    "taxonomy_for_checkpoint": ("config", "taxonomy_for_checkpoint"),
    "load_cosmx_channel": ("io_images", "load_cosmx_channel"),
    "percentile_normalize": ("io_images", "percentile_normalize"),
    "read_he_pixel_size": ("io_images", "read_he_pixel_size"),
    "SzudzikDecoder": ("labels", "SzudzikDecoder"),
    "LookupDecoder": ("labels", "LookupDecoder"),
    "decoder_for": ("labels", "decoder_for"),
    "SUPPORTED_PLATFORMS": ("platforms", "SUPPORTED_PLATFORMS"),
    "load_xenium": ("xenium", "load_xenium"),
    "XeniumInputs": ("xenium", "XeniumInputs"),
    "rasterize_boundaries": ("xenium", "rasterize_boundaries"),
    "read_boundaries": ("xenium", "read_boundaries"),
    "load_morphology": ("xenium", "load_morphology"),
    "load_cells_metadata": ("xenium", "load_cells_metadata"),
    "resolve_morphology_path": ("xenium", "resolve_morphology_path"),
    "resolve_boundaries_path": ("xenium", "resolve_boundaries_path"),
    "build_stitch_command": ("stitch", "build_command"),
    "STITCH_CHANNELS": ("stitch", "STITCH_CHANNELS"),
    "BatchPaths": ("batch", "BatchPaths"),
    "read_batch_manifest": ("batch", "read_manifest"),
    "run_hovernext_pass": ("batch", "run_hovernext_pass"),
    "build_sample_hovernext_config": ("batch", "build_sample_hovernext_config"),
    "resolve_sample_paths": ("batch", "resolve_sample_paths"),
    "validate_sample": ("batch", "validate_sample"),
    "build_batch_config": ("batch", "build_config"),
    "subset_shared_metadata": ("batch", "subset_shared_metadata"),
    "load_orientation_thumbs": ("orient_picker", "load_orientation_thumbs"),
    "ORIENTATIONS": ("orient_picker", "ORIENTATIONS"),
    "resolve_slide_tissue_name": ("sample_mask", "resolve_slide_tissue_name"),
    "run_inference": ("hovernext", "run_inference"),
    "discover_class_files": ("hovernext", "discover_class_files"),
    "identify_taxonomy": ("hovernext", "identify_taxonomy"),
    "describe_output": ("hovernext", "describe_output"),
    "find_hovernext_output": ("hovernext", "find_hovernext_output"),
    "resolve_output_dir": ("hovernext", "resolve_output_dir"),
    "output_is_complete": ("hovernext", "output_is_complete"),
    "ensure_ndpi_support": ("hovernext", "ensure_ndpi_support"),
    "build_command": ("hovernext", "build_command"),
    "score_artifacts": ("alignment_qc", "score_artifacts"),
    "score_from_overlay_tiff": ("alignment_qc", "score_from_overlay_tiff"),
    "tissue_mask": ("alignment_qc", "tissue_mask"),
    "footprint_bounds": ("alignment_qc", "footprint_bounds"),
    "nuclei_in_footprint": ("matching_qc", "nuclei_in_footprint"),
    "match_metrics": ("sweep", "match_metrics"),
    "VariantResult": ("sweep", "VariantResult"),
    "load_cosmx": ("io_images", "load_cosmx"),
    "CosmxImages": ("io_images", "CosmxImages"),
    "HEImages": ("io_images", "HEImages"),
    "unpair_szudzik": ("pairing", "unpair_szudzik"),
    "pair_szudzik": ("pairing", "pair_szudzik"),
    "build_cell_ids": ("pairing", "build_cell_ids"),
    "LabelDecoder": ("labels", "LabelDecoder"),
    "BatchResult": ("batch", "BatchResult"),
    "SampleMask": ("sample_mask", "SampleMask"),
    "PipelineArtifacts": ("pipeline", "PipelineArtifacts"),
    "read_manifest": ("pipeline", "read_manifest"),
    "CentroidFrameCheck": ("points", "CentroidFrameCheck"),
    "AlignmentScore": ("alignment_qc", "AlignmentScore"),
    "FootprintMatchMetrics": ("matching_qc", "FootprintMatchMetrics"),
    "CentroidDistance": ("matching_qc", "CentroidDistance"),
    "LabelStats": ("matching_qc", "LabelStats"),
    "probe_dataframe": ("probe", "probe_dataframe"),
    "HEProbe": ("probe", "HEProbe"),
    "load_transforms": ("registration", "load_transforms"),
    "warp_image": ("registration", "warp_image"),
    "warp_rgb": ("registration", "warp_rgb"),
    "RegistrationResult": ("registration", "RegistrationResult"),
}


class MovedNameError(ImportError):
    """A name that lives in a submodule, not at the top level of ``sharp``.

    An ImportError, so ``from sharp import NAME`` shows where to import it
    from; note that ``hasattr(sharp, NAME)`` raises it too, for these names.
    """


def _submodules():
    import pkgutil

    return {m.name for m in pkgutil.iter_modules(__path__)}


def __getattr__(name):
    if name in _MOVED:
        module, orig = _MOVED[name]
        line = f"from sharp.{module} import {orig}" + (
            f" as {name}" if orig != name else "")
        raise MovedNameError(
            f"{name!r} is not part of sharp's top-level API; it lives in "
            f"sharp.{module}:\n    {line}",
            name=name,
        )
    if not name.startswith("_") and name in _submodules():
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | _submodules())

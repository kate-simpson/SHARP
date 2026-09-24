"""The top-level API: what it must contain, and how moved names behave."""
import importlib
import re
from pathlib import Path

import pytest

import sharp

# Every sharp name the STAR Protocols text uses (code and prose), as of v1.0.0.
# Trimming one of these would break the protocol's instructions.
PROTOCOL_NAMES = ['HoverNextConfig', 'PixelSizes', 'PlatformInputs', 'RegistrationConfig', 'StitchConfig', '__version__', 'build_final_dataframe', 'build_label_to_fov', 'capture_footprint', 'compare_variants', 'decode_cell_ids', 'discover_he_variants', 'estimate_syn_memory_gb', 'find_stitch_executable', 'fovs_for_sample', 'get_hovernext_dir', 'he_coverage_ratio', 'hn_vs_celltype_crosstab', 'join_metadata', 'launch_orientation_picker', 'load_he', 'load_hovernext', 'load_platform', 'load_platform_metadata', 'load_points', 'mask_cosmx_to_fovs', 'match_metrics_in_footprint', 'meta_columns_for', 'orient_points_to_moving', 'orientation_grid', 'pad_to_common_canvas', 'per_cosmx_cell_composition', 'per_sample_match_summary', 'plot_centroids_over_tissue', 'plot_fov_panels', 'plot_orientation_check', 'plot_registration_stage', 'probe_he_file', 'probe_he_files', 'probe_report', 'read_experiment', 'read_he_pixel_size_detail', 'read_labvals', 'recommend_work_mpp', 'register', 'resolve_pixel_size', 'run_batch', 'run_he_sweep', 'run_pipeline', 'save_random_fov_patches_pdf', 'save_three_channel_tiff', 'save_transforms', 'save_work_canvases', 'score_alignment', 'stitch_cosmx', 'stitched_subpaths', 'warp_centroids', 'write_manifest']


# Names the protocol's revision adds (see the step-9 checklist): the new names
# of two renamed functions, and five functions its new code calls.
PLANNED_PROTOCOL_NAMES = ['per_cell_composition', 'save_random_patches_pdf', 'check_centroid_frame', 'label_stats', 'induced_offset_response', 'centroid_distance', 'he_crop_bounds_from_run']


def test_top_level_is_exactly_the_protocols_names():
    extra = sorted(set(sharp.__all__) - set(PROTOCOL_NAMES) - set(PLANNED_PROTOCOL_NAMES))
    assert not extra, f"top-level names the protocol does not use: {extra}"


def test_every_protocol_name_is_at_the_top_level():
    missing = [n for n in PROTOCOL_NAMES if n not in sharp.__all__]
    assert not missing, f"protocol names missing from sharp.__all__: {missing}"
    for n in PROTOCOL_NAMES:
        getattr(sharp, n)


def test_every_name_the_readme_imports_is_at_the_top_level():
    """Import statements inside the README's Python code blocks (not its prose)."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    code = "\n".join(re.findall(r"```python\n(.*?)```", readme, flags=re.S))
    names = set()
    for m in re.finditer(r"^\s*from sharp import (\([^)]*\)|[^\n]+)", code, flags=re.M):
        names |= {n.strip() for n in m.group(1).strip("()").replace("\n", ",").split(",")
                  if n.strip()}
    assert len(names) > 10, f"README import parsing looks broken: {sorted(names)}"
    missing = sorted(n for n in names if n not in sharp.__all__)
    assert not missing, f"README imports missing from the top level: {missing}"


def test_all_is_importable_and_star_exports_exactly_it():
    for n in sharp.__all__:
        getattr(sharp, n)
    ns = {}
    exec("from sharp import *", ns)
    assert set(ns) - {"__builtins__"} == set(sharp.__all__)


def test_moved_names_live_where_the_hint_says():
    assert sharp._MOVED, "no moved names recorded"
    for name, (module, orig) in sharp._MOVED.items():
        obj = getattr(importlib.import_module(f"sharp.{module}"), orig)
        assert obj is not None
        with pytest.raises(sharp.MovedNameError, match=re.escape(f"sharp.{module}")):
            getattr(sharp, name)


def test_from_import_of_a_moved_name_shows_the_hint():
    with pytest.raises(ImportError, match=r"sharp\.alignment_qc"):
        exec("from sharp import score_from_overlay_tiff", {})


def test_unknown_names_are_plain_attribute_errors():
    assert not hasattr(sharp, "no_such_name")
    with pytest.raises(AttributeError):
        sharp.no_such_name


def test_dir_shows_the_public_api_and_submodules():
    d = dir(sharp)
    assert set(sharp.__all__) <= set(d)
    assert "alignment_qc" in d and "sweep" in d
    assert not set(sharp._MOVED) & set(d)
    assert sharp.sweep.run_he_sweep is sharp.run_he_sweep

"""Tests for saved-transform reuse.

Reusing a transform fitted in a different geometry is a silent-correctness bug:
the pipeline finishes, writes plausible numbers, and every coordinate is wrong.
So these tests are mostly about the cases where reuse must be REFUSED.
"""

import json

import pytest

from sharp.config import RegistrationConfig
from sharp.pipeline import _reusable_transforms


CANVAS = (5886, 11172)


def _write_manifest(out_dir, tmp_path, **overrides):
    """Write a manifest resembling one of the completed Xenium runs."""
    tdir = tmp_path / "transforms"
    tdir.mkdir(exist_ok=True)
    syn = tdir / "syn_fwd_0.nii.gz"
    aff = tdir / "affine_fwd_0.mat"
    for f in (syn, aff):
        f.write_bytes(b"stub")

    man = {
        "PLATFORM": "xenium",
        "WORK_MPP": 1.0,
        "HE_FULL_MPP": 0.2737389878075894,
        "HE_PYRAMID_DOWNSAMPLE": 4,
        "h_e_orientation": {"rot90_k": 1, "fliplr": False},
        "work_canvas_shape_HxW": list(CANVAS),
        "ants_transforms": {
            "syn_fwd": [str(syn)],
            "affine_fwd": [str(aff)],
        },
    }
    man.update(overrides)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pipeline_manifest.json").write_text(json.dumps(man))
    return man


def _cfg(tmp_path, **kw):
    cfg = RegistrationConfig(
        platform="xenium", xenium_dir=tmp_path, out_dir=tmp_path / "out",
        he_rot90_k=1, he_fliplr=False, **kw
    )
    cfg.pixels.he_full_mpp = 0.2737389878075894
    return cfg


# --------------------------------------------------------------------------- #
# the happy path
# --------------------------------------------------------------------------- #
def test_reuses_when_everything_matches(tmp_path):
    out = tmp_path / "out"
    _write_manifest(out, tmp_path)
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is not None and why == "ok"
    assert reg.syn_fwd and reg.syn_fwd[0].endswith("syn_fwd_0.nii.gz")


# --------------------------------------------------------------------------- #
# every refusal case
# --------------------------------------------------------------------------- #
def test_refuses_when_no_manifest(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is None and "no previous manifest" in why


def test_refuses_when_manifest_corrupt(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "pipeline_manifest.json").write_text("{not json")
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is None and "unreadable" in why


def test_refuses_when_pixel_size_changed(tmp_path):
    """The exact failure the sweep's default-mpp bug would have produced."""
    out = tmp_path / "out"
    _write_manifest(out, tmp_path, HE_FULL_MPP=0.2274)
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is None and "HE_FULL_MPP changed" in why


def test_refuses_when_work_mpp_changed(tmp_path):
    out = tmp_path / "out"
    _write_manifest(out, tmp_path, WORK_MPP=2.0)
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is None and "WORK_MPP changed" in why


def test_refuses_when_platform_changed(tmp_path):
    out = tmp_path / "out"
    _write_manifest(out, tmp_path, PLATFORM="cosmx")
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is None and "PLATFORM changed" in why


def test_refuses_when_downsample_changed(tmp_path):
    out = tmp_path / "out"
    _write_manifest(out, tmp_path, HE_PYRAMID_DOWNSAMPLE=2)
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is None and "HE_PYRAMID_DOWNSAMPLE changed" in why


@pytest.mark.parametrize("saved", [
    {"rot90_k": 1, "fliplr": True},
    {"rot90_k": 3, "fliplr": False},
    {"rot90_k": 0, "fliplr": False},
])
def test_refuses_when_orientation_changed(tmp_path, saved):
    out = tmp_path / "out"
    _write_manifest(out, tmp_path, h_e_orientation=saved)
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is None and "orientation changed" in why


def test_refuses_when_canvas_shape_changed(tmp_path):
    """A different H&E variant with different dimensions must not reuse."""
    out = tmp_path / "out"
    _write_manifest(out, tmp_path)
    reg, why = _reusable_transforms(out, _cfg(tmp_path), (5865, 10861))
    assert reg is None and "canvas shape changed" in why


def test_refuses_when_transform_file_deleted(tmp_path):
    out = tmp_path / "out"
    man = _write_manifest(out, tmp_path)
    from pathlib import Path
    Path(man["ants_transforms"]["syn_fwd"][0]).unlink()
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is None and "missing from disk" in why


def test_refuses_when_no_syn_transform_recorded(tmp_path):
    out = tmp_path / "out"
    _write_manifest(out, tmp_path, ants_transforms={"rigid_fwd": []})
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is None and "no SyN forward transform" in why


def test_refuses_on_pre_reuse_manifest(tmp_path):
    """Older manifests lack the keys needed to validate; re-register instead."""
    out = tmp_path / "out"
    man = _write_manifest(out, tmp_path)
    del man["HE_FULL_MPP"]
    (out / "pipeline_manifest.json").write_text(json.dumps(man))
    reg, why = _reusable_transforms(out, _cfg(tmp_path), CANVAS)
    assert reg is None and "predates reuse support" in why


def test_reuse_can_be_disabled_in_config(tmp_path):
    cfg = _cfg(tmp_path)
    assert cfg.reuse_transforms is True
    cfg2 = _cfg(tmp_path, reuse_transforms=False)
    assert cfg2.reuse_transforms is False


# --------------------------------------------------------------------------- #
# saving transforms that were reused must not copy a file onto itself
# --------------------------------------------------------------------------- #
def test_save_transforms_tolerates_reused_paths(tmp_path):
    """Regression: reuse puts out_dir's own transform paths into the result,
    so save_transforms would call shutil.copy(src, src) and raise."""
    from sharp.registration import RegistrationResult, save_transforms

    out = tmp_path / "out"
    tdir = out / "transforms"
    tdir.mkdir(parents=True)
    syn = tdir / "syn_fwd_0.nii.gz"
    rig = tdir / "rigid_fwd_0.mat"
    syn.write_bytes(b"syn")
    rig.write_bytes(b"rigid")

    reg = RegistrationResult(
        rigid_fwd=[str(rig)], rigid_inv=[], affine_fwd=[], affine_inv=[],
        syn_fwd=[str(syn)], syn_inv=[],
    )
    saved = save_transforms(reg, out)          # must not raise
    assert saved["syn_fwd"] == [str(syn)]
    assert saved["rigid_fwd"] == [str(rig)]
    assert syn.read_bytes() == b"syn"          # untouched


def test_save_transforms_still_copies_external_files(tmp_path):
    from sharp.registration import RegistrationResult, save_transforms

    src_dir = tmp_path / "ants_tmp"
    src_dir.mkdir()
    syn = src_dir / "whatever0Warp.nii.gz"
    syn.write_bytes(b"payload")

    out = tmp_path / "out"
    reg = RegistrationResult(
        rigid_fwd=[], rigid_inv=[], affine_fwd=[], affine_inv=[],
        syn_fwd=[str(syn)], syn_inv=[],
    )
    saved = save_transforms(reg, out)
    dst = out / "transforms" / "syn_fwd_0.nii.gz"
    assert dst.exists() and dst.read_bytes() == b"payload"
    assert saved["syn_fwd"] == [str(dst)]

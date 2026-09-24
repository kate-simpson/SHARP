"""Tests for the stitch module (no real stitch-images binary required)."""

import sys

import pytest

from sharp.stitch import (
    StitchConfig,
    build_command,
    output_is_complete,
    resolve_executable,
    stitch_cosmx,
    stitched_subpaths,
)


def _make_inputs(tmp_path):
    cs = tmp_path / "CellStatsDir"
    rs = tmp_path / "RunSummary"
    cs.mkdir()
    rs.mkdir()
    (rs / "S1_FOV_Locations.csv").write_text("fov,x,y\n1,0,0\n")
    return cs, rs


def test_output_is_complete(tmp_path):
    out = tmp_path / "stitched"
    assert output_is_complete(out) is False
    out.mkdir()
    assert output_is_complete(out) is False  # empty
    # a pre-existing non-empty folder must NOT count as complete
    (out / "some_unrelated_file.txt").write_text("x")
    assert output_is_complete(out) is False
    # only a real images/DNA + images/labels layout counts
    (out / "images" / "DNA").mkdir(parents=True)
    assert output_is_complete(out) is False  # labels still missing
    (out / "images" / "labels").mkdir(parents=True)
    assert output_is_complete(out) is True


def test_stitched_subpaths():
    dna, labels = stitched_subpaths("C:/projects/cosmx_stitched")
    assert dna.as_posix().endswith("cosmx_stitched/images/DNA")
    assert labels.as_posix().endswith("cosmx_stitched/images/labels")


def test_resolve_executable_direct_path(tmp_path):
    exe = tmp_path / "stitch-images.exe"
    exe.write_text("#!/bin/sh\n")
    assert resolve_executable(str(exe)) == str(exe)


def test_resolve_executable_missing():
    with pytest.raises(FileNotFoundError):
        resolve_executable("definitely-not-a-real-binary-xyz")


def test_build_command_basic(tmp_path):
    cs, rs = _make_inputs(tmp_path)
    exe = tmp_path / "stitch-images"
    exe.write_text("#!/bin/sh\n")
    cfg = StitchConfig(
        cellstats_dir=cs, runsummary_dir=rs,
        output_zarr=tmp_path / "out", um_per_px=0.1203,
        stitch_executable=str(exe),
    )
    cmd = build_command(cfg)
    assert str(cs) in cmd and str(rs) in cmd
    i = cmd.index("-u")
    assert cmd[i + 1] == "0.1203"
    # offsets dir passed with -f, input with -i
    assert cmd[cmd.index("-f") + 1] == str(rs)
    assert cmd[cmd.index("-i") + 1] == str(cs)


def test_build_command_optional_flags(tmp_path):
    cs, rs = _make_inputs(tmp_path)
    exe = tmp_path / "stitch-images"
    exe.write_text("#!/bin/sh\n")
    cfg = StitchConfig(
        cellstats_dir=cs, runsummary_dir=rs, output_zarr=tmp_path / "out",
        labels_only=True, zslice=2, dotzarr=True, stitch_executable=str(exe),
        extra_args=["--something", "x"],
    )
    cmd = build_command(cfg)
    assert "-l" in cmd
    assert cmd[cmd.index("-z") + 1] == "2"
    assert "--dotzarr" in cmd
    assert cmd[-2:] == ["--something", "x"]


def test_build_command_missing_inputs(tmp_path):
    cfg = StitchConfig(
        cellstats_dir=tmp_path / "nope", runsummary_dir=tmp_path / "nope2",
        output_zarr=tmp_path / "out",
    )
    with pytest.raises(FileNotFoundError):
        build_command(cfg)


def test_stitch_reuses_existing(tmp_path):
    cs, rs = _make_inputs(tmp_path)
    out = tmp_path / "stitched"
    (out / "images" / "DNA").mkdir(parents=True)
    (out / "images" / "labels").mkdir(parents=True)
    cfg = StitchConfig(
        cellstats_dir=cs, runsummary_dir=rs, output_zarr=out,
    )
    # Should short-circuit without ever invoking the (nonexistent) binary.
    assert stitch_cosmx(cfg, verbose=False) == out


def test_stitch_runs_fake_binary(tmp_path):
    """Use a tiny python script as a stand-in stitch-images that creates output."""
    cs, rs = _make_inputs(tmp_path)
    out = tmp_path / "stitched"

    fake = tmp_path / "fake_stitch.py"
    fake.write_text(
        "import sys, os\n"
        "args = sys.argv\n"
        "o = args[args.index('-o') + 1]\n"
        "os.makedirs(os.path.join(o, 'images', 'DNA'), exist_ok=True)\n"
        "os.makedirs(os.path.join(o, 'images', 'labels'), exist_ok=True)\n"
        "open(os.path.join(o, 'images', 'DNA', '.zarray'), 'w').close()\n"
    )
    cfg = StitchConfig(
        cellstats_dir=cs, runsummary_dir=rs, output_zarr=out,
        stitch_executable=sys.executable,
        extra_args=[],  # the script path is injected below
    )
    # Prepend the fake script so the command is: python fake_stitch.py -i ... -o ...
    import sharp.stitch as stitch_mod
    orig_build = stitch_mod.build_command

    def patched_build(c):
        cmd = orig_build(c)
        return [cmd[0], str(fake)] + cmd[1:]

    stitch_mod.build_command = patched_build
    try:
        result = stitch_cosmx(cfg, verbose=False)
    finally:
        stitch_mod.build_command = orig_build
    assert result == out
    assert (out / "images" / "DNA").is_dir()

"""Tests for the hovernext module (no GPU / real repo required)."""

import platform

import pytest

from sharp.hovernext import (
    HoverNextConfig,
    build_command,
    ensure_ndpi_support,
    get_hovernext_dir,
    output_is_complete,
    resolve_output_dir,
)


def _make_output(tmp_path, files=("pred_epithelial-cell.tsv",)):
    d = tmp_path / "slideA"
    d.mkdir()
    for f in files:
        (d / f).write_text("x\ty\n10\t20\n")
    return d


def test_output_is_complete_any(tmp_path):
    d = _make_output(tmp_path)
    assert output_is_complete(d) is True
    assert output_is_complete(tmp_path / "nope") is False


def test_output_is_complete_require_all(tmp_path):
    d = _make_output(tmp_path)  # only one class file present
    assert output_is_complete(d, require_all=True) is False


def test_resolve_output_dir_ok_and_fail(tmp_path):
    d = _make_output(tmp_path)
    assert resolve_output_dir(d) == d
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        resolve_output_dir(empty)


def test_mode_detection(tmp_path):
    adopt = HoverNextConfig(output_dir=_make_output(tmp_path))
    assert adopt.mode == "adopt"
    run = HoverNextConfig(
        repo_dir=tmp_path, input_slide=tmp_path / "s.ndpi", output_root=tmp_path
    )
    assert run.mode == "run"


def test_derived_output_dir(tmp_path):
    cfg = HoverNextConfig(
        repo_dir=tmp_path, input_slide=tmp_path / "slide01.ndpi", output_root=tmp_path / "res"
    )
    assert cfg.derived_output_dir() == tmp_path / "res" / "slide01"


def test_build_command_basic(tmp_path):
    cfg = HoverNextConfig(
        repo_dir=tmp_path, input_slide=tmp_path / "s.ndpi", output_root=tmp_path / "res",
        checkpoint="lizard_convnextv2_large", tta=4, pp_tiling=10, pp_workers=15,
    )
    cmd = build_command(cfg)
    assert str((tmp_path / "main.py")) in cmd
    assert "--cp" in cmd and "lizard_convnextv2_large" in cmd
    # inf_workers always 0 on Windows; here we just confirm the flag is present
    i = cmd.index("--inf_workers")
    assert cmd[i + 1] == "0"
    if platform.system() == "Windows":
        assert cmd[i + 1] == "0"


def test_ensure_ndpi_support_patches_and_is_idempotent(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    data_utils = src / "data_utils.py"
    data_utils.write_text(
        'extension = pathlib.Path(path).suffix\n'
        'if (\n'
        '    extension != ".svs"\n'
        '    and extension != ".mrxs"\n'
        '    and extension != ".tif"\n'
        '    and extension != ".czi"\n'
        '):\n'
        '    raise NotImplementedError(\n'
        '        "Only *.svs, *.tif, *.czi, and *.mrxs files supported"\n'
        '    )\n'
    )
    assert ensure_ndpi_support(tmp_path) is True
    text = data_utils.read_text()
    assert '.ndpi' in text
    assert 'and .ndpi files supported' or '.ndpi files supported' in text
    # second call is a no-op
    assert ensure_ndpi_support(tmp_path) is False


def test_get_hovernext_dir_adopt(tmp_path):
    d = _make_output(tmp_path)
    cfg = HoverNextConfig(output_dir=d)
    assert get_hovernext_dir(cfg, verbose=False) == d


def test_get_hovernext_dir_adopt_missing_raises(tmp_path):
    cfg = HoverNextConfig()  # neither run nor adopt info
    with pytest.raises(ValueError):
        get_hovernext_dir(cfg, verbose=False)


def test_run_mode_reuses_existing_output(tmp_path):
    # repo_dir + input_slide => run mode, but a complete output already exists,
    # so run_inference should short-circuit without invoking main.py.
    repo = tmp_path / "repo"
    (repo).mkdir()
    (repo / "main.py").write_text("# stub\n")
    output_root = tmp_path / "res"
    out = output_root / "slide01"
    out.mkdir(parents=True)
    (out / "pred_epithelial-cell.tsv").write_text("x\ty\n1\t2\n")

    cfg = HoverNextConfig(
        repo_dir=repo,
        input_slide=tmp_path / "slide01.ndpi",
        output_root=output_root,
    )
    assert get_hovernext_dir(cfg, verbose=False) == out

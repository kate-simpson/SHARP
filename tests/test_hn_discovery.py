"""Checkpoint-agnostic Hover-Next class discovery (v0.9.4).

The package used to hardcode Lizard-Mitosis' seven class filenames, so a
PanNuke run -- or any other checkpoint -- produced a directory it refused to
read. These tests pin the replacement behavior: discover the vocabulary from
what the run actually wrote, name it when recognizable, and fail loudly rather
than silently when an explicitly configured vocabulary does not match.

Everything runs on synthetic directories; no weights, GPU, or slides required.
"""

import pytest

from sharp.config import (
    HN_CLASSES_LIZARD,
    HN_CLASSES_PANNUKE,
    class_files_for_checkpoint,
    taxonomy_for_checkpoint,
)
from sharp.hovernext import (
    HoverNextConfig,
    describe_output,
    discover_class_files,
    identify_taxonomy,
    output_is_complete,
    resolve_output_dir,
    run_inference,
)
from sharp.points import load_hovernext

LIZARD_FILES = sorted(HN_CLASSES_LIZARD.values())
PANNUKE_FILES = sorted(HN_CLASSES_PANNUKE.values())


def _make_dir(tmp_path, name, files, rows=2):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files):
        body = "x\ty\n" + "".join(
            f"{10 * i + j}\t{20 * i + j}\n" for j in range(rows)
        )
        (d / f).write_text(body)
    return d


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def test_discovers_lizard_vocabulary(tmp_path):
    d = _make_dir(tmp_path, "lz", LIZARD_FILES)
    found = discover_class_files(d)
    assert set(found.values()) == set(LIZARD_FILES)
    assert "epithelial-cell" in found  # class name is the filename stem
    assert identify_taxonomy(found) == "lizard"


def test_discovers_pannuke_vocabulary(tmp_path):
    d = _make_dir(tmp_path, "pn", PANNUKE_FILES)
    found = discover_class_files(d)
    assert set(found.values()) == set(PANNUKE_FILES)
    assert identify_taxonomy(found) == "pannuke"


def test_discovers_unknown_vocabulary(tmp_path):
    """A checkpoint this package has never heard of must still load."""
    d = _make_dir(tmp_path, "future", ["pred_myeloid.tsv", "pred_astrocyte.tsv"])
    found = discover_class_files(d)
    assert sorted(found) == ["astrocyte", "myeloid"]
    assert identify_taxonomy(found) == "unknown"
    assert output_is_complete(d) is True  # unknown != unusable


def test_discovery_ignores_non_pred_files(tmp_path):
    d = _make_dir(tmp_path, "mixed", ["pred_lymphocyte.tsv"])
    (d / "class_inst.json").write_text("{}")
    (d / "notes.tsv").write_text("x\ty\n")
    (d / "pred_something.txt").write_text("nope")
    assert set(discover_class_files(d)) == {"lymphocyte"}


def test_discovery_on_missing_or_empty_dir(tmp_path):
    assert discover_class_files(tmp_path / "nope") == {}
    empty = tmp_path / "empty"
    empty.mkdir()
    assert discover_class_files(empty) == {}
    assert output_is_complete(empty) is False


def test_partial_run_still_identifies_taxonomy(tmp_path):
    """Hover-Next omits files for classes with zero detections."""
    d = _make_dir(tmp_path, "partial", ["pred_neoplastic.tsv", "pred_dead.tsv"])
    assert identify_taxonomy(discover_class_files(d)) == "pannuke"
    assert output_is_complete(d) is True
    assert output_is_complete(d, require_all=True) is False


# --------------------------------------------------------------------------- #
# the regression this release exists for
# --------------------------------------------------------------------------- #
def test_pannuke_output_loads_without_configuration(tmp_path):
    """v0.9.3 raised FileNotFoundError here; the whole point of the change."""
    d = _make_dir(tmp_path, "pn", PANNUKE_FILES)
    assert resolve_output_dir(d) == d
    hn = load_hovernext(d)
    assert len(hn) == 2 * len(PANNUKE_FILES)
    assert set(hn["hovernext_class"]) == set(HN_CLASSES_PANNUKE)
    assert hn["hovernext_id"].is_unique


def test_explicit_lizard_map_on_pannuke_dir_fails_loudly(tmp_path):
    """Pinning a vocabulary must not silently load a partial/empty set."""
    d = _make_dir(tmp_path, "pn", PANNUKE_FILES)
    assert output_is_complete(d, class_files=HN_CLASSES_LIZARD) is False
    with pytest.raises(FileNotFoundError) as exc:
        resolve_output_dir(d, class_files=HN_CLASSES_LIZARD)
    msg = str(exc.value)
    assert "pannuke" in msg  # tells you what it actually found
    assert "hn_class_files=None" in msg  # and how to fix it


def test_partial_name_overlap_does_not_load_silently(tmp_path):
    """'pred_epithelial.tsv' (PanNuke) must not satisfy a Lizard config.

    Lizard's file is 'pred_epithelial-cell.tsv'. If matching were ever
    loosened to prefixes, a PanNuke directory would load exactly one class and
    look like a successful run with 80% of the nuclei missing.
    """
    d = _make_dir(tmp_path, "pn", PANNUKE_FILES)
    assert output_is_complete(d, class_files={"epithelial": "pred_epithelial-cell.tsv"}) is False


# --------------------------------------------------------------------------- #
# checkpoint <-> taxonomy plumbing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "cp,expected",
    [
        ("lizard_convnextv2_large", "lizard"),
        ("lizard_convnextv2_tiny", "lizard"),
        ("pannuke_convnextv2_tiny_1", "pannuke"),
        ("pannuke_convnextv2_tiny_1,pannuke_convnextv2_tiny_2", "pannuke"),
        ("some_future_checkpoint", None),
        ("", None),
        (None, None),
    ],
)
def test_taxonomy_for_checkpoint(cp, expected):
    assert taxonomy_for_checkpoint(cp) == expected


def test_class_files_for_checkpoint():
    assert class_files_for_checkpoint("pannuke_convnextv2_tiny_1") == HN_CLASSES_PANNUKE
    assert class_files_for_checkpoint("lizard_convnextv2_large") == HN_CLASSES_LIZARD
    assert class_files_for_checkpoint("mystery_net") is None


def test_checkpoint_slug_and_subdir(tmp_path):
    cfg = HoverNextConfig(
        repo_dir=tmp_path,
        input_slide=tmp_path / "slide01.ndpi",
        output_root=tmp_path / "res",
        checkpoint="pannuke_convnextv2_tiny_1,pannuke_convnextv2_tiny_2",
        checkpoint_subdir=True,
    )
    assert cfg.checkpoint_slug == "pannuke_convnextv2_tiny_1+pannuke_convnextv2_tiny_2"
    assert cfg.taxonomy == "pannuke"
    assert cfg.derived_output_dir() == (
        tmp_path / "res" / cfg.checkpoint_slug / "slide01"
    )


def test_checkpoint_subdir_off_preserves_old_layout(tmp_path):
    """Default must not move where existing runs look for their output."""
    cfg = HoverNextConfig(
        repo_dir=tmp_path,
        input_slide=tmp_path / "slide01.ndpi",
        output_root=tmp_path / "res",
        checkpoint="pannuke_convnextv2_tiny_1",
    )
    assert cfg.derived_output_dir() == tmp_path / "res" / "slide01"


def test_reuse_refuses_foreign_checkpoint_output(tmp_path):
    """The collision Hover-Next's slide-named output folders make possible."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "main.py").write_text("# stub\n")
    _make_dir(tmp_path, "res/slide01", LIZARD_FILES)  # a previous Lizard run

    cfg = HoverNextConfig(
        repo_dir=repo,
        input_slide=tmp_path / "slide01.ndpi",
        output_root=tmp_path / "res",
        checkpoint="pannuke_convnextv2_tiny_1",
    )
    with pytest.raises(RuntimeError, match="already holds a 'lizard' segmentation"):
        run_inference(cfg, verbose=False)


def test_reuse_accepts_matching_checkpoint_output(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "main.py").write_text("# stub\n")
    out = _make_dir(tmp_path, "res/slide01", LIZARD_FILES)

    cfg = HoverNextConfig(
        repo_dir=repo,
        input_slide=tmp_path / "slide01.ndpi",
        output_root=tmp_path / "res",
        checkpoint="lizard_convnextv2_large",
    )
    assert run_inference(cfg, verbose=False) == out


def test_describe_output_shape(tmp_path):
    d = _make_dir(tmp_path, "pn", PANNUKE_FILES)
    info = describe_output(d)
    assert info["taxonomy"] == "pannuke"
    assert info["n_class_files"] == len(PANNUKE_FILES)
    assert "neoplastic" in info["classes"]

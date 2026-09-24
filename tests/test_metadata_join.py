"""The metadata join must not multiply rows, and must not match nothing."""
import pandas as pd
import pytest

from sharp import join_metadata, load_platform_metadata, RegistrationConfig


def _warped(ids=("c_1_1_1", "c_1_1_2", None)):
    return pd.DataFrame({
        "hovernext_id": [f"n{i}" for i in range(len(ids))],
        "warped_x_workpx": [1.0] * len(ids),
        "cell_ID": list(ids),
    })


def _meta(ids, celltype="Epi", **extra):
    return pd.DataFrame({"cell_ID": list(ids),
                         "predicted_celltype": [celltype] * len(ids), **extra})


def test_one_row_per_cell_joins_without_changing_the_row_count():
    w = _warped()
    out = join_metadata(w, _meta(["c_1_1_1", "c_1_1_2", "c_1_9_9"]))
    assert len(out) == len(w)
    assert out["predicted_celltype"].tolist()[:2] == ["Epi", "Epi"]


def test_pooled_metadata_is_refused_instead_of_multiplying_rows():
    """Two runs in one CSV repeat cell_ID: the inflation this guards against."""
    pooled = pd.concat([
        _meta(["c_1_1_1", "c_1_1_2"], celltype="Epi"),
        _meta(["c_1_1_1", "c_1_1_2"], celltype="Imm"),      # a second run
    ], ignore_index=True)
    with pytest.raises(ValueError, match="slide_tissue_name|multiply"):
        join_metadata(_warped(), pooled)
    # without the guard the join would inflate
    assert len(join_metadata(_warped(), pooled, strict=False)) > len(_warped())


def test_rows_that_are_exact_duplicates_are_collapsed():
    dup = pd.concat([_meta(["c_1_1_1", "c_1_1_2"])] * 2, ignore_index=True)
    assert len(join_metadata(_warped(), dup)) == len(_warped())


def test_metadata_that_matches_nothing_is_refused():
    """The slide_id trap: identifiers built for slide 2, metadata numbered 1."""
    with pytest.raises(ValueError, match="config.slide_id"):
        join_metadata(_warped(["c_2_1_1", "c_2_1_2"]), _meta(["c_1_1_1", "c_1_1_2"]))


def test_unmatched_nuclei_alone_are_fine():
    out = join_metadata(_warped(["c_1_1_1", None, None]), _meta(["c_1_1_1"]))
    assert len(out) == 3 and out["predicted_celltype"].isna().sum() == 2


def test_pooled_csv_is_scoped_by_slide_tissue_name(tmp_path):
    csv = tmp_path / "meta.csv"
    pd.DataFrame({
        "cell_ID": ["c_1_1_1", "c_1_1_2", "c_1_1_1", "c_1_1_2"],
        "Run_Tissue_name": ["runA", "runA", "runB", "runB"],
        "predicted_celltype": ["Epi", "Epi", "Imm", "Imm"],
    }).to_csv(csv, index=False)

    cfg = RegistrationConfig(platform="cosmx", meta_path=csv, slide_tissue_name="runB")
    meta = load_platform_metadata(cfg)
    assert len(meta) == 2 and set(meta["predicted_celltype"]) == {"Imm"}
    # and the scoped table joins cleanly
    assert len(join_metadata(_warped(), meta)) == 3

    # an unscoped read of the same file is what the guard catches
    unscoped = load_platform_metadata(RegistrationConfig(platform="cosmx", meta_path=csv))
    assert len(unscoped) == 4
    with pytest.raises(ValueError):
        join_metadata(_warped(), unscoped)


def test_an_unknown_slide_name_says_what_is_available(tmp_path):
    csv = tmp_path / "meta.csv"
    pd.DataFrame({"cell_ID": ["c_1_1_1"], "Run_Tissue_name": ["runA"]}).to_csv(csv, index=False)
    cfg = RegistrationConfig(platform="cosmx", meta_path=csv, slide_tissue_name="runZ")
    with pytest.raises(ValueError, match="runA"):
        load_platform_metadata(cfg)


def test_a_low_join_rate_points_at_qc_filtering_first():
    """A partial join rate is a QC pass rate, not a slide_id bug: a wrong slide
    number matches nothing at all, which join_metadata refuses outright."""
    from sharp.pipeline import _low_metadata_match_message

    msg = _low_metadata_match_message(36.4, 120_000, 330_000)
    assert "36.4%" in msg and "120,000" in msg and "330,000" in msg
    assert "QC filtering rate" in msg and "slide_id" in msg
    assert msg.index("QC filtering rate") < msg.index("slide_id")

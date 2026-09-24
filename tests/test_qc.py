import pytest
"""Tests for QC summary functions (regression for include_groups removal)."""

import numpy as np
import pandas as pd

from sharp.qc import per_cosmx_cell_composition, per_sample_match_summary
from sharp.pairing import pair_szudzik


def _final():
    return pd.DataFrame({
        "cell_ID": ["c_1_3_1", "c_1_3_1", "c_1_3_2", "c_1_5_1", None],
        "hovernext_class": ["epithelial", "lymphocyte", "epithelial", "plasma", "eosinophil"],
        "fov": [3, 3, 3, 5, 0],
        "predicted_celltype": ["Epi", "Epi", "Epi", "Plasma", None],
    })


def test_per_cosmx_cell_composition():
    comp = per_cosmx_cell_composition(_final()).set_index("cell_ID")
    assert comp.loc["c_1_3_1", "n_hn_nuclei"] == 2
    assert comp.loc["c_1_3_1", "is_homogeneous"] == False
    assert comp.loc["c_1_3_2", "is_homogeneous"] == True


def test_per_sample_match_summary():
    final = _final()
    meta = pd.DataFrame({
        "cell_ID": ["c_1_3_1", "c_1_3_2", "c_1_5_1"],
        "fov": [3, 3, 5], "sample": ["A", "A", "B"],
    })
    labels = np.zeros((50, 50), dtype="uint32")
    labels[5, 5] = int(pair_szudzik(np.array([3]), np.array([1]))[0])
    labels[10, 10] = int(pair_szudzik(np.array([3]), np.array([2]))[0])
    labels[20, 20] = int(pair_szudzik(np.array([5]), np.array([1]))[0])

    summ = per_sample_match_summary(final, meta, labels=labels).set_index("sample")
    assert set(summ.index) == {"A", "B"}
    assert summ.loc["A", "total_cosmx_cells"] == 2
    assert summ.loc["B", "total_cosmx_cells"] == 1


def test_random_fov_patches_pdf(tmp_path):
    import numpy as np
    from sharp.qc import save_random_fov_patches_pdf

    rng = np.random.default_rng(0)
    fixed = np.zeros((1000, 1000), np.float32)
    fixed[200:800, 200:800] = rng.random((600, 600)) * 0.5 + 0.3
    moving = np.zeros_like(fixed)
    moving[205:805, 205:805] = rng.random((600, 600)) * 0.5 + 0.3

    out = tmp_path / "patches.pdf"
    res = save_random_fov_patches_pdf(fixed, moving, out, n=4, patch_um=256, work_mpp=1.0)
    assert res is not None
    assert out.exists() and out.stat().st_size > 1000


def test_random_fov_patches_pdf_no_tissue(tmp_path):
    import numpy as np
    from sharp.qc import save_random_fov_patches_pdf

    blank = np.zeros((100, 100), np.float32)
    res = save_random_fov_patches_pdf(blank, blank, tmp_path / "x.pdf")
    assert res is None


# --------------------------------------------------------------------------- #
# overlay TIFF stage selection
# --------------------------------------------------------------------------- #
def test_overlay_defaults_differ_between_entry_points():
    """Documented asymmetry, worth pinning so it can't drift silently.

    run_pipeline writes overlays by default; run_batch does not, because the
    files are ~0.6 GB each on a 200 MP canvas and a batch usually writes to a
    network share.
    """
    import inspect
    from sharp.pipeline import run_pipeline
    from sharp.batch import run_batch

    assert inspect.signature(run_pipeline).parameters["save_overlays"].default is True
    assert inspect.signature(run_batch).parameters["save_overlays"].default is False


def test_run_batch_forwards_overlay_settings(tmp_path, monkeypatch):
    import pandas as pd
    import sharp.batch as batch

    pd.DataFrame([{"sample_ID": "S1", "HE_ID": "a.svs", "experiment": "e",
                   "original_cosmx_ID": "S1"}]).to_csv(tmp_path / "m.csv", index=False)
    (tmp_path / "HE_Images").mkdir()
    for d in ("CellStatsDir", "RunSummary"):
        (tmp_path / "S1" / d).mkdir(parents=True)
    (tmp_path / "HE_Images" / "a.svs").write_bytes(b"x")

    seen = {}

    def fake_pipeline(config, **kw):
        seen.update(kw)
        raise RuntimeError("stop here")

    monkeypatch.setattr(batch, "run_pipeline", fake_pipeline)
    batch.run_batch(
        manifest_path=tmp_path / "m.csv", root=tmp_path,
        cosmx_subdir=".", ndpi_subdir="HE_Images", output_root=tmp_path / "out",
        save_overlays=True, overlay_stages=["syn"], verbose=False, he_full_mpp=0.25,
    )
    assert seen["save_overlays"] is True
    assert seen["overlay_stages"] == ["syn"]


@pytest.mark.parametrize("stages,stage,expected", [
    (None, "syn", True),          # None means every stage
    (None, "pre", True),
    (["syn"], "syn", True),
    (["syn"], "rigid", False),    # the point: skip the ones you won't look at
    (["syn"], "pre", False),
    (["SyN"], "syn", True),       # case-insensitive
    (["pre", "syn"], "affine", False),
    ([], "syn", False),           # explicit empty = none
])
def test_overlay_stage_selection(stages, stage, expected):
    """Mirrors the _overlay_wanted predicate in run_pipeline."""
    want = None if stages is None else {s.strip().lower() for s in stages}
    assert (want is None or stage.lower() in want) is expected


def test_per_cell_composition_matches_the_per_group_reference():
    from sharp.qc import per_cell_composition

    rng = np.random.default_rng(1)
    n = 3000
    cell = rng.integers(0, 800, n).astype(str).astype(object)
    cell[rng.random(n) < 0.1] = None
    final = pd.DataFrame({
        "cell_ID": cell,
        "hovernext_class": rng.choice(["epithelial", "lymphocyte", "plasma", "stroma"], n),
    })
    got = per_cell_composition(final).set_index("cell_ID")
    matched = final.dropna(subset=["cell_ID"])
    groups = dict(list(matched.groupby("cell_ID")))
    assert list(got.index) == sorted(groups)
    for cid, g in groups.items():
        vc = g["hovernext_class"].value_counts()
        row = got.loc[cid]
        assert row["n_hn_nuclei"] == len(g)
        assert row["n_hn_classes"] == g["hovernext_class"].nunique()
        assert row["is_homogeneous"] == (g["hovernext_class"].nunique() == 1)
        # most frequent class; ties go to the alphabetically first
        assert row["dominant_hn_class"] == sorted(vc.index[vc == vc.max()])[0]


def test_composition_of_an_unmatched_table_is_empty():
    from sharp.qc import per_cell_composition
    out = per_cell_composition(pd.DataFrame({"cell_ID": [None, None],
                                             "hovernext_class": ["a", "b"]}))
    assert len(out) == 0 and "n_hn_nuclei" in out.columns


def test_crosstab_counts_sole_occupants_only():
    from sharp.qc import hn_vs_celltype_crosstab
    ct = hn_vs_celltype_crosstab(_final())
    # c_1_3_1 holds two nuclei and is left out
    assert int(ct.values.sum()) == 2
    assert ct.loc["epithelial", "Epi"] == 1 and ct.loc["plasma", "Plasma"] == 1


def test_old_names_remain_as_aliases():
    import sharp
    assert sharp.per_cosmx_cell_composition is sharp.per_cell_composition
    assert sharp.save_random_fov_patches_pdf is sharp.save_random_patches_pdf

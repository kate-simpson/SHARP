"""Tests for the batch driver (no stitching/registration actually run)."""

import pandas as pd
import pytest

from sharp.batch import (
    read_manifest,
    resolve_sample_paths,
    subset_shared_metadata,
    validate_sample,
    run_batch,
)


def _write_manifest(tmp_path, rows):
    df = pd.DataFrame(rows)
    p = tmp_path / "manifest.csv"
    df.to_csv(p, index=False)
    return p


def _make_sample_tree(root, sample_id, he_id):
    cs = root / "CosMx" / sample_id / "CellStatsDir"
    rs = root / "CosMx" / sample_id / "RunSummary"
    cs.mkdir(parents=True)
    rs.mkdir(parents=True)
    (rs / "x_FOV_Locations.csv").write_text("fov,x,y\n1,0,0\n")
    ndpi = root / "ndpi"
    ndpi.mkdir(exist_ok=True)
    (ndpi / he_id).write_text("fake he")


def test_read_manifest_ok(tmp_path):
    p = _write_manifest(tmp_path, [
        {"experiment": "e1", "original_cosmx_ID": "o1", "HE_ID": "a.ndpi", "sample_ID": "A"},
    ])
    df = read_manifest(p)
    assert len(df) == 1


def test_read_manifest_missing_column(tmp_path):
    p = _write_manifest(tmp_path, [{"experiment": "e1", "HE_ID": "a.ndpi", "sample_ID": "A"}])
    with pytest.raises(ValueError, match="missing required column"):
        read_manifest(p)


def test_resolve_sample_paths(tmp_path):
    row = pd.Series({"experiment": "e1", "original_cosmx_ID": "o1",
                     "HE_ID": "slideA.ndpi", "sample_ID": "SMP01-00001"})
    paths = resolve_sample_paths(row, tmp_path)
    assert paths.sample_id == "SMP01-00001"
    assert paths.cellstats_dir.as_posix().endswith("CosMx/SMP01-00001/CellStatsDir")
    assert paths.runsummary_dir.as_posix().endswith("CosMx/SMP01-00001/RunSummary")
    assert paths.he_path.as_posix().endswith("ndpi/slideA.ndpi")
    assert paths.out_dir.as_posix().endswith("registration_out/SMP01-00001")
    assert paths.stitched_zarr.as_posix().endswith("registration_out/SMP01-00001/stitched")


def test_validate_sample_reports_missing(tmp_path):
    row = pd.Series({"experiment": "e1", "original_cosmx_ID": "o1",
                     "HE_ID": "a.ndpi", "sample_ID": "A"})
    paths = resolve_sample_paths(row, tmp_path)
    problems = validate_sample(paths)
    assert len(problems) == 3  # CellStatsDir, RunSummary, H&E all missing


def test_validate_sample_ok(tmp_path):
    _make_sample_tree(tmp_path, "A", "a.ndpi")
    row = pd.Series({"experiment": "e1", "original_cosmx_ID": "o1",
                     "HE_ID": "a.ndpi", "sample_ID": "A"})
    paths = resolve_sample_paths(row, tmp_path)
    assert validate_sample(paths) == []


def test_run_batch_dry_run(tmp_path):
    _make_sample_tree(tmp_path, "A", "a.ndpi")
    _make_sample_tree(tmp_path, "B", "b.ndpi")
    p = _write_manifest(tmp_path, [
        {"experiment": "e", "original_cosmx_ID": "o1", "HE_ID": "a.ndpi", "sample_ID": "A"},
        {"experiment": "e", "original_cosmx_ID": "o2", "HE_ID": "b.ndpi", "sample_ID": "B"},
    ])
    results = run_batch(
        p, tmp_path, stitch_executable="stitch-images",
        dry_run=True, verbose=False, he_full_mpp=0.25,
    )
    assert len(results) == 2
    assert all(r.status == "ok" and r.message == "dry-run" for r in results)
    assert (tmp_path / "registration_out" / "batch_summary.json").exists()


def test_run_batch_skips_missing_sample(tmp_path):
    # A is complete, B is missing its CosMx folders
    _make_sample_tree(tmp_path, "A", "a.ndpi")
    (tmp_path / "ndpi" / "b.ndpi").write_text("he")  # only the H&E for B exists
    p = _write_manifest(tmp_path, [
        {"experiment": "e", "original_cosmx_ID": "o1", "HE_ID": "a.ndpi", "sample_ID": "A"},
        {"experiment": "e", "original_cosmx_ID": "o2", "HE_ID": "b.ndpi", "sample_ID": "B"},
    ])
    results = run_batch(
        p, tmp_path, stitch_executable="stitch-images",
        dry_run=True, verbose=False, he_full_mpp=0.25,
    )
    by_id = {r.sample_id: r for r in results}
    assert by_id["A"].status == "ok"
    assert by_id["B"].status == "skipped"


def test_run_batch_only_samples_filter(tmp_path):
    _make_sample_tree(tmp_path, "A", "a.ndpi")
    _make_sample_tree(tmp_path, "B", "b.ndpi")
    p = _write_manifest(tmp_path, [
        {"experiment": "e", "original_cosmx_ID": "o1", "HE_ID": "a.ndpi", "sample_ID": "A"},
        {"experiment": "e", "original_cosmx_ID": "o2", "HE_ID": "b.ndpi", "sample_ID": "B"},
    ])
    results = run_batch(
        p, tmp_path, stitch_executable="stitch-images",
        dry_run=True, verbose=False, only_samples=["B"], he_full_mpp=0.25,
    )
    assert len(results) == 1
    assert results[0].sample_id == "B"


def test_subset_shared_metadata(tmp_path):
    import pandas as pd
    meta = pd.DataFrame({
        "cell_ID": ["c1", "c2", "c3", "c4"],
        "sample": ["XYZ1234567", "ABC9876543", "OTHER", "XYZ1234567"],
        "predicted_celltype": ["epi", "lym", "epi", "con"],
    })
    mp = tmp_path / "big_meta.csv"
    meta.to_csv(mp, index=False)

    out = tmp_path / "sub.csv"
    res = subset_shared_metadata(mp, ["XYZ1234567", "ABC9876543"], out)
    assert res == out
    sub = pd.read_csv(out)
    assert set(sub["sample"]) == {"XYZ1234567", "ABC9876543"}
    assert len(sub) == 3  # two WPS + one AGS, OTHER excluded


def test_subset_shared_metadata_separator_insensitive(tmp_path):
    import pandas as pd
    # metadata uses dots/dashes AND leading zeros, manifest uses concatenated ids
    meta = pd.DataFrame({
        "cell_ID": ["c1", "c2", "c3", "c4"],
        "sample": ["XYZ12.34567", "ABC98-76543", "ABC45-00678", "ZZZ99.00000"],
    })
    mp = tmp_path / "m.csv"
    meta.to_csv(mp, index=False)
    out = tmp_path / "sub.csv"
    # manifest tokens lack the leading zeros (ABC45.678) and separators
    res = subset_shared_metadata(mp, ["XYZ1234567", "ABC9876543", "ABC45.678"], out)
    assert res == out
    sub = pd.read_csv(out)
    assert set(sub["sample"]) == {"XYZ12.34567", "ABC98-76543", "ABC45-00678"}


def test_subset_shared_metadata_no_match(tmp_path):
    import pandas as pd
    meta = pd.DataFrame({"cell_ID": ["c1"], "sample": ["XYZ999"]})
    mp = tmp_path / "m.csv"
    meta.to_csv(mp, index=False)
    res = subset_shared_metadata(mp, ["NOPE000"], tmp_path / "out.csv")
    assert res is None


def test_subset_shared_metadata_missing_column(tmp_path):
    import pandas as pd
    import pytest
    meta = pd.DataFrame({"cell_ID": ["c1"]})
    mp = tmp_path / "m.csv"
    meta.to_csv(mp, index=False)
    with pytest.raises(ValueError, match="no 'sample' column"):
        subset_shared_metadata(mp, ["X"], tmp_path / "out.csv")


def test_run_batch_shared_he_is_whole_slide(tmp_path):
    """Two samples sharing one H&E -> ONE whole-slide run, slide-level folder."""
    _make_sample_tree(tmp_path, "SLIDE_A", "he1.ndpi")
    p = _write_manifest(tmp_path, [
        {"experiment": "e", "original_cosmx_ID": "o", "HE_ID": "he1.ndpi",
         "sample_ID": "SLIDE_A", "sample": "SAMP1"},
        {"experiment": "e", "original_cosmx_ID": "o", "HE_ID": "he1.ndpi",
         "sample_ID": "SLIDE_A", "sample": "SAMP2"},
    ])
    results = run_batch(
        p, tmp_path, stitch_executable="stitch-images",
        dry_run=True, verbose=False, he_full_mpp=0.25,
    )
    # one group (shared HE_ID) -> one result, slide-level folder
    assert len(results) == 1
    assert (tmp_path / "registration_out" / "SLIDE_A").exists()


def test_run_batch_single_sample_he_is_masked(tmp_path):
    """One sample on its own H&E -> masked run, per-sample folder."""
    _make_sample_tree(tmp_path, "SLIDE_B", "he2.ndpi")
    p = _write_manifest(tmp_path, [
        {"experiment": "e", "original_cosmx_ID": "o", "HE_ID": "he2.ndpi",
         "sample_ID": "SLIDE_B", "sample": "ONLYSAMP"},
    ])
    results = run_batch(
        p, tmp_path, stitch_executable="stitch-images",
        dry_run=True, verbose=False, he_full_mpp=0.25,
    )
    assert len(results) == 1
    assert results[0].sample_id == "ONLYSAMP"
    assert (tmp_path / "registration_out" / "ONLYSAMP").exists()


def test_run_batch_per_row_orientation_override(tmp_path):
    _make_sample_tree(tmp_path, "SLIDE_C", "he3.ndpi")
    p = _write_manifest(tmp_path, [
        {"experiment": "e", "original_cosmx_ID": "o", "HE_ID": "he3.ndpi",
         "sample_ID": "SLIDE_C", "sample": "S1", "he_rot90_k": 3, "he_fliplr": "False"},
    ])
    results = run_batch(
        p, tmp_path, stitch_executable="stitch-images",
        dry_run=True, verbose=False, he_full_mpp=0.25,
    )
    assert results[0].status == "ok"


def test_run_batch_accepts_flat_layout_subdirs():
    """`cosmx_subdir='.'` + `ndpi_subdir='HE_Images'` must reach the resolver.

    A flat export puts sample folders directly under the root next to an
    HE_Images/ folder, rather than the CosMx/ + ndpi/ layout the defaults
    assume. Before this, run_batch silently built paths to nowhere because it
    called resolve_sample_paths without forwarding either subdir.
    """
    import inspect
    from sharp.batch import run_batch

    sig = inspect.signature(run_batch)
    assert sig.parameters["cosmx_subdir"].default == "CosMx"
    assert sig.parameters["ndpi_subdir"].default == "ndpi"

    src = inspect.getsource(run_batch)
    assert "cosmx_subdir=cosmx_subdir" in src, "not forwarded to resolve_sample_paths"
    assert "ndpi_subdir=ndpi_subdir" in src, "not forwarded to resolve_sample_paths"


def test_resolve_sample_paths_flat_layout(tmp_path):
    import pandas as pd
    from sharp.batch import resolve_sample_paths

    row = pd.Series({"sample_ID": "STUDY_CR_COL_A1_S01",
                     "HE_ID": "STUDY_HECR_COL_A1_S01.tif",
                     "experiment": "St.Jude",
                     "original_cosmx_ID": "STUDY_CR_COL_A1_S01"})
    p = resolve_sample_paths(row, tmp_path, cosmx_subdir=".", ndpi_subdir="HE_Images")
    assert p.cellstats_dir == tmp_path / "STUDY_CR_COL_A1_S01" / "CellStatsDir"
    assert p.he_path == tmp_path / "HE_Images" / "STUDY_HECR_COL_A1_S01.tif"


# --------------------------------------------------------------------------- #
# Hover-Next inference inside run_batch
# --------------------------------------------------------------------------- #
def _batch_paths(tmp_path, sample="S1"):
    from sharp.batch import BatchPaths
    return BatchPaths(
        sample_id=sample, he_id="HE_S1.svs", experiment="site",
        original_cosmx_id=sample,
        cellstats_dir=tmp_path / sample / "CellStatsDir",
        runsummary_dir=tmp_path / sample / "RunSummary",
        he_path=tmp_path / "HE_Images" / "HE_S1.svs",
        out_dir=tmp_path / "out" / sample,
        stitched_zarr=tmp_path / "out" / sample / "stitched",
    )


def test_template_fields_are_not_dropped(tmp_path):
    """Every tunable on the template must reach the per-sample config.

    The original specialization copied only repo_dir/checkpoint/tta/python and
    silently discarded pp_workers, extra_args, force_rerun and the rest -- so
    tuning the template did nothing and there was no error to notice.
    """
    from sharp.batch import build_sample_hovernext_config
    from sharp.hovernext import HoverNextConfig

    template = HoverNextConfig(
        repo_dir=tmp_path / "repo",
        checkpoint="pannuke_convnextv2_tiny_1",
        tta=2, inf_workers=0, pp_tiling=7, pp_workers=3,
        python_executable="C:/envs/hovernext/python.exe",
        extra_args=["--some_flag", "1"],
        patch_ndpi=False, force_rerun=True,
        checkpoint_subdir=True,
    )
    cfg = build_sample_hovernext_config(template, _batch_paths(tmp_path))

    for field in ("checkpoint", "tta", "inf_workers", "pp_tiling", "pp_workers",
                  "python_executable", "extra_args", "patch_ndpi",
                  "force_rerun", "checkpoint_subdir"):
        assert getattr(cfg, field) == getattr(template, field), f"{field} dropped"
    # per-sample bits are the only things overridden
    assert cfg.input_slide == tmp_path / "HE_Images" / "HE_S1.svs"
    assert cfg.mode == "run"


def test_hovernext_output_root_redirects_off_the_share(tmp_path):
    from sharp.batch import build_sample_hovernext_config
    from sharp.hovernext import HoverNextConfig

    template = HoverNextConfig(repo_dir=tmp_path / "repo", checkpoint="lizard_convnextv2_large")
    paths = _batch_paths(tmp_path)

    default = build_sample_hovernext_config(template, paths)
    assert default.output_root == paths.out_dir / "hovernext"

    local = build_sample_hovernext_config(template, paths, tmp_path / "scratch")
    assert local.output_root == tmp_path / "scratch" / "S1"
    # Hover-Next names the leaf after the H&E stem, not the sample
    assert local.derived_output_dir() == tmp_path / "scratch" / "S1" / "HE_S1"


def test_hovernext_pass_runs_every_sample_and_reports(tmp_path, monkeypatch, capsys):
    """Front-loaded pass: one failure must not stop the others."""
    import pandas as pd
    import sharp.batch as batch
    from sharp.hovernext import HoverNextConfig

    (tmp_path / "HE_Images").mkdir()
    df_rows = []
    for s in ("S1", "S2", "S3"):
        (tmp_path / "HE_Images" / f"HE_{s}.svs").write_bytes(b"x")
        df_rows.append({"sample_ID": s, "HE_ID": f"HE_{s}.svs",
                        "experiment": "e", "original_cosmx_ID": s})
    df = pd.DataFrame(df_rows)

    calls = []

    def fake_get(cfg, verbose=True):
        calls.append(cfg.input_slide.name)
        if "S2" in cfg.input_slide.name:
            raise RuntimeError("CUDA out of memory")
        return cfg.derived_output_dir()

    monkeypatch.setattr(batch, "get_hovernext_dir", fake_get)

    outcomes = batch.run_hovernext_pass(
        df, tmp_path,
        HoverNextConfig(repo_dir=tmp_path / "repo", checkpoint="pannuke_convnextv2_tiny_1"),
        cosmx_subdir=".", ndpi_subdir="HE_Images",
        hovernext_output_root=tmp_path / "scratch", verbose=False,
    )
    assert calls == ["HE_S1.svs", "HE_S2.svs", "HE_S3.svs"]   # S2 didn't abort the pass
    assert outcomes["S1"] == "ok" and outcomes["S3"] == "ok"
    assert "CUDA out of memory" in outcomes["S2"]


def test_batch_aborts_early_on_broken_hovernext_env(tmp_path, monkeypatch):
    """A bad inference env must fail before any stitching or registration."""
    import pandas as pd
    import sharp.batch as batch
    from sharp.hovernext import HoverNextConfig

    pd.DataFrame([{"sample_ID": "S1", "HE_ID": "HE_S1.svs",
                   "experiment": "e", "original_cosmx_ID": "S1"}]
                 ).to_csv(tmp_path / "m.csv", index=False)

    monkeypatch.setattr(batch, "check_environment",
                        lambda cfg, verbose=False: (False, "No module named 'zarr'"))
    monkeypatch.setattr(batch, "run_pipeline",
                        lambda *a, **k: pytest.fail("pipeline ran despite bad env"))

    with pytest.raises(RuntimeError, match="environment check failed"):
        batch.run_batch(
            manifest_path=tmp_path / "m.csv", root=tmp_path,
            stitch_executable="stitch-images",
            hovernext_template=HoverNextConfig(repo_dir=tmp_path / "repo"),
            verbose=False, he_full_mpp=0.25,
        )


# --------------------------------------------------------------------------- #
# AtoMx SIP nesting: CellStatsDir / RunSummary are not directly under <sample>
# --------------------------------------------------------------------------- #
def _atomx(sample_dir, *run_rels, decoys=()):
    """Create an AtoMx-style export: <sample>/RawFiles/<slot>/<ts>/{CellStatsDir,RunSummary}."""
    for rel in run_rels:
        for d in ("CellStatsDir", "RunSummary", "AnalysisResults"):
            (sample_dir / rel / d).mkdir(parents=True, exist_ok=True)
    for rel in decoys:
        (sample_dir / rel).mkdir(parents=True, exist_ok=True)
    return sample_dir


def test_finds_run_dir_nested_under_rawfiles(tmp_path):
    from sharp.batch import find_atomx_run_dir

    s = _atomx(tmp_path / "STUDY_CR_ILE_A1_S01",
               "RawFiles/STUDY_ILE_A1_3_SITEB_RUN_1_010124_SITEA/20240101_000000")
    found, all_found = find_atomx_run_dir(s)
    assert found == s / "RawFiles/STUDY_ILE_A1_3_SITEB_RUN_1_010124_SITEA/20240101_000000"
    assert all_found == [found]


def test_flat_layout_still_found(tmp_path):
    """The pre-existing <sample>/CellStatsDir layout must keep working."""
    from sharp.batch import find_atomx_run_dir

    s = _atomx(tmp_path / "flat", ".")
    found, _ = find_atomx_run_dir(s)
    assert found == s


def test_requires_both_in_the_same_directory(tmp_path):
    """A lone CellStatsDir must not match.

    Pairing a CellStatsDir from one run with a RunSummary from another yields a
    stitch that completes and is silently misaligned, so both have to come from
    the same folder.
    """
    from sharp.batch import find_atomx_run_dir

    s = tmp_path / "half"
    (s / "RawFiles/runA/ts1/CellStatsDir").mkdir(parents=True)
    (s / "RawFiles/runB/ts2/RunSummary").mkdir(parents=True)
    found, all_found = find_atomx_run_dir(s)
    assert found is None and all_found == []


def test_multiple_runs_picks_most_recent_and_reports_all(tmp_path):
    from sharp.batch import find_atomx_run_dir

    s = _atomx(tmp_path / "rerun",
               "RawFiles/slot/20230105_120000",
               "RawFiles/slot/20230301_090000")
    found, all_found = find_atomx_run_dir(s)
    assert len(all_found) == 2
    assert found == s / "RawFiles/slot/20230301_090000"   # timestamps sort chronologically


def test_search_depth_is_bounded(tmp_path):
    """`root` is usually a network share; the walk must not run away."""
    from sharp.batch import find_atomx_run_dir

    s = _atomx(tmp_path / "deep", "a/b/c/d/e/f/g")
    assert find_atomx_run_dir(s, max_depth=3)[0] is None
    assert find_atomx_run_dir(s, max_depth=8)[0] == s / "a/b/c/d/e/f/g"


def test_resolve_sample_paths_discovers_nested_dirs(tmp_path):
    import pandas as pd
    from sharp.batch import resolve_sample_paths, validate_sample

    run = "RawFiles/STUDY_ILE_A1_3_SITEB/20240101_000000"
    _atomx(tmp_path / "STUDY_CR_ILE_A1_S01", run)
    (tmp_path / "HE_Images").mkdir()
    (tmp_path / "HE_Images" / "HE.tif").write_bytes(b"x")

    row = pd.Series({"sample_ID": "STUDY_CR_ILE_A1_S01", "HE_ID": "HE.tif",
                     "experiment": "SITE1", "original_cosmx_ID": "x"})
    p = resolve_sample_paths(row, tmp_path, cosmx_subdir=".", ndpi_subdir="HE_Images")
    assert p.st_run_dir == tmp_path / "STUDY_CR_ILE_A1_S01" / run
    assert p.cellstats_dir == p.st_run_dir / "CellStatsDir"
    assert validate_sample(p) == []


def test_st_run_dir_column_overrides_search(tmp_path):
    """A pinned column wins, and works both absolute and sample-relative."""
    import pandas as pd
    from sharp.batch import resolve_sample_paths

    s = _atomx(tmp_path / "S1", "RawFiles/slot/20240101_000000",
               "RawFiles/slot/20250101_000000")
    (tmp_path / "HE_Images").mkdir()
    base = {"sample_ID": "S1", "HE_ID": "HE.tif", "experiment": "e",
            "original_cosmx_ID": "S1"}
    pinned = s / "RawFiles/slot/20240101_000000"        # the OLDER run

    for value in (str(pinned), "RawFiles/slot/20240101_000000"):
        row = pd.Series({**base, "st_run_dir": value})
        p = resolve_sample_paths(row, tmp_path, cosmx_subdir=".", ndpi_subdir="HE_Images")
        assert p.cellstats_dir == pinned / "CellStatsDir", value


def test_blank_st_run_dir_falls_back_to_search(tmp_path):
    """Empty/NaN cells in the column must not defeat discovery."""
    import pandas as pd
    from sharp.batch import resolve_sample_paths

    run = "RawFiles/slot/20240101_000000"
    _atomx(tmp_path / "S1", run)
    (tmp_path / "HE_Images").mkdir()
    base = {"sample_ID": "S1", "HE_ID": "HE.tif", "experiment": "e",
            "original_cosmx_ID": "S1"}
    for blank in ("", "   ", float("nan"), None):
        row = pd.Series({**base, "st_run_dir": blank})
        p = resolve_sample_paths(row, tmp_path, cosmx_subdir=".", ndpi_subdir="HE_Images")
        assert p.st_run_dir == tmp_path / "S1" / run, repr(blank)


def test_validate_message_names_the_folder_searched(tmp_path):
    import pandas as pd
    from sharp.batch import resolve_sample_paths, validate_sample

    (tmp_path / "S1" / "RawFiles").mkdir(parents=True)   # export present but empty
    (tmp_path / "HE_Images").mkdir()
    row = pd.Series({"sample_ID": "S1", "HE_ID": "HE.tif", "experiment": "e",
                     "original_cosmx_ID": "S1"})
    p = resolve_sample_paths(row, tmp_path, cosmx_subdir=".", ndpi_subdir="HE_Images")
    msgs = validate_sample(p)
    assert any("searched under" in m and "S1" in m for m in msgs)


# --------------------------------------------------------------------------- #
# output_root + stitch-images discovery
# --------------------------------------------------------------------------- #
def test_output_root_overrides_root_outputs_subdir(tmp_path):
    """Results can live somewhere other than beside the raw data."""
    import pandas as pd
    from sharp.batch import resolve_sample_paths

    row = pd.Series({"sample_ID": "S1", "HE_ID": "HE.tif", "experiment": "e",
                     "original_cosmx_ID": "S1"})
    data_root = tmp_path / "Lab" / "STUDY"
    results_root = tmp_path / "lab_share" / "project" / "cohort"

    default = resolve_sample_paths(row, data_root, cosmx_subdir=".", ndpi_subdir="HE_Images")
    assert default.out_dir == data_root / "registration_out" / "S1"

    p = resolve_sample_paths(row, data_root, cosmx_subdir=".", ndpi_subdir="HE_Images",
                             output_root=results_root)
    assert p.out_dir == results_root / "S1"
    assert p.stitched_zarr == results_root / "S1" / "stitched"
    # inputs are unaffected
    assert p.he_path == data_root / "HE_Images" / "HE.tif"


def test_batch_writes_summary_under_output_root(tmp_path, monkeypatch):
    import json
    import pandas as pd
    import sharp.batch as batch

    pd.DataFrame([{"sample_ID": "S1", "HE_ID": "HE.tif",
                   "experiment": "e", "original_cosmx_ID": "S1"}]
                 ).to_csv(tmp_path / "m.csv", index=False)
    results_root = tmp_path / "elsewhere" / "cohort"

    batch.run_batch(
        manifest_path=tmp_path / "m.csv", root=tmp_path / "data",
        output_root=results_root,
        stitch_executable="stitch-images",
        dry_run=True, verbose=False, he_full_mpp=0.25,
    )
    assert (results_root / "batch_summary.json").exists()
    assert not (tmp_path / "data" / "registration_out").exists()


def test_missing_stitcher_warns_but_does_not_abort(tmp_path, monkeypatch, capsys):
    """Re-runs over already-stitched zarrs never invoke stitch-images."""
    import pandas as pd
    import sharp.batch as batch

    pd.DataFrame([{"sample_ID": "S1", "HE_ID": "HE.tif",
                   "experiment": "e", "original_cosmx_ID": "S1"}]
                 ).to_csv(tmp_path / "m.csv", index=False)

    def boom(_):
        raise FileNotFoundError("Could not find 'stitch-images'")
    monkeypatch.setattr(batch, "resolve_stitch_executable", boom)

    # reaches the sample loop (and skips on missing inputs) rather than raising
    results = batch.run_batch(
        manifest_path=tmp_path / "m.csv", root=tmp_path,
        output_root=tmp_path / "out", verbose=False, he_full_mpp=0.25,
    )
    assert "WARNING" in capsys.readouterr().out
    assert [r.status for r in results] == ["skipped"]


def test_find_stitch_executable_searches_sibling_envs(tmp_path, monkeypatch):
    import sharp.stitch as stitch

    envs = tmp_path / "miniconda3" / "envs"
    exe = envs / "napari_cosmx" / "Scripts" / "stitch-images.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("stub")
    (envs / "hovernext" / "Scripts").mkdir(parents=True)   # decoy env, no exe

    monkeypatch.setattr(stitch.shutil, "which", lambda _: None)
    monkeypatch.setattr(stitch.Path, "home", classmethod(lambda cls: tmp_path))
    assert stitch.find_stitch_executable() == str(exe)


def test_resolve_executable_prefers_explicit_path(tmp_path, monkeypatch):
    import sharp.stitch as stitch

    explicit = tmp_path / "custom" / "stitch-images.exe"
    explicit.parent.mkdir(parents=True)
    explicit.write_text("stub")
    monkeypatch.setattr(stitch, "find_stitch_executable",
                        lambda *a, **k: "/should/not/be/used")
    assert stitch.resolve_executable(str(explicit)) == str(explicit)


def test_resolve_executable_error_is_actionable(monkeypatch):
    import pytest as _pytest
    import sharp.stitch as stitch

    monkeypatch.setattr(stitch.shutil, "which", lambda _: None)
    monkeypatch.setattr(stitch, "find_stitch_executable", lambda *a, **k: None)
    with _pytest.raises(FileNotFoundError) as e:
        stitch.resolve_executable(None)
    msg = str(e.value)
    assert "where.exe stitch-images" in msg      # how to find it
    assert "napari" in msg                        # which env it's in


# --------------------------------------------------------------------------- #
# per-sample pixel size
# --------------------------------------------------------------------------- #
def test_manifest_he_full_mpp_column_overrides_batch_default(tmp_path, monkeypatch):
    """Two scanners in one manifest rarely share a pixel size."""
    import pandas as pd
    import sharp.batch as batch

    pd.DataFrame([
        {"sample_ID": "S1", "HE_ID": "a.tif", "experiment": "SITE1",
         "original_cosmx_ID": "S1", "he_full_mpp": 0.5},
        {"sample_ID": "S2", "HE_ID": "b.svs", "experiment": "SITE2",
         "original_cosmx_ID": "S2", "he_full_mpp": ""},       # blank -> the he_full_mpp argument
    ]).to_csv(tmp_path / "m.csv", index=False)

    # inputs must exist or the samples are skipped before build_config
    (tmp_path / "HE_Images").mkdir()
    for s, he in (("S1", "a.tif"), ("S2", "b.svs")):
        for d in ("CellStatsDir", "RunSummary"):
            (tmp_path / s / d).mkdir(parents=True)
        (tmp_path / "HE_Images" / he).write_bytes(b"x")

    seen = {}
    real_build = batch.build_config

    def spy(paths, **kw):
        seen[paths.sample_id] = kw["he_full_mpp"]
        return real_build(paths, **kw)

    monkeypatch.setattr(batch, "build_config", spy)
    batch.run_batch(
        manifest_path=tmp_path / "m.csv", root=tmp_path,
        cosmx_subdir=".", ndpi_subdir="HE_Images",
        output_root=tmp_path / "out", he_full_mpp=0.2274,
        dry_run=True, verbose=False,
    )
    assert seen["S1"] == 0.5      # per-row override applied
    assert seen["S2"] == 0.2274   # blank cell falls back


# --------------------------------------------------------------------------- #
# adopting Hover-Next output nested under checkpoint_subdir
# --------------------------------------------------------------------------- #
def _hn_output(d, files=("pred_neoplastic.tsv", "pred_inflammatory.tsv")):
    d.mkdir(parents=True, exist_ok=True)
    for f in files:
        (d / f).write_text("x\ty\n10\t20\n")
    return d


def test_hovernext_root_finds_nested_output(tmp_path):
    """`checkpoint_subdir=True` puts predictions two levels down.

    Testing only that <hovernext_root>/<sample_id> exists handed the pipeline
    an empty directory, failing later and far from the cause.
    """
    import pandas as pd
    from sharp.batch import resolve_sample_paths

    hn_root = tmp_path / "hn"
    target = _hn_output(hn_root / "S1" / "pannuke_convnextv2_tiny_1" / "HE_S1")
    (tmp_path / "HE_Images").mkdir()

    row = pd.Series({"sample_ID": "S1", "HE_ID": "HE_S1.svs",
                     "experiment": "e", "original_cosmx_ID": "S1"})
    p = resolve_sample_paths(row, tmp_path, cosmx_subdir=".", ndpi_subdir="HE_Images",
                             hovernext_root=hn_root)
    assert p.hovernext_dir == target


def test_hovernext_root_still_finds_flat_output(tmp_path):
    import pandas as pd
    from sharp.batch import resolve_sample_paths

    hn_root = tmp_path / "hn"
    target = _hn_output(hn_root / "S1")
    (tmp_path / "HE_Images").mkdir()
    row = pd.Series({"sample_ID": "S1", "HE_ID": "HE_S1.svs",
                     "experiment": "e", "original_cosmx_ID": "S1"})
    p = resolve_sample_paths(row, tmp_path, cosmx_subdir=".", ndpi_subdir="HE_Images",
                             hovernext_root=hn_root)
    assert p.hovernext_dir == target


def test_hovernext_root_none_when_no_predictions(tmp_path):
    """An existing but empty sample folder must resolve to None, not itself."""
    import pandas as pd
    from sharp.batch import resolve_sample_paths

    hn_root = tmp_path / "hn"
    (hn_root / "S1" / "pannuke_convnextv2_tiny_1").mkdir(parents=True)
    (tmp_path / "HE_Images").mkdir()
    row = pd.Series({"sample_ID": "S1", "HE_ID": "HE_S1.svs",
                     "experiment": "e", "original_cosmx_ID": "S1"})
    p = resolve_sample_paths(row, tmp_path, cosmx_subdir=".", ndpi_subdir="HE_Images",
                             hovernext_root=hn_root)
    assert p.hovernext_dir is None


def test_hovernext_dir_column_overrides_search(tmp_path):
    import pandas as pd
    from sharp.batch import resolve_sample_paths

    hn_root = tmp_path / "hn"
    _hn_output(hn_root / "S1" / "pannuke_convnextv2_tiny_1" / "HE_S1")
    pinned = _hn_output(tmp_path / "elsewhere" / "lizard_run")
    (tmp_path / "HE_Images").mkdir()

    row = pd.Series({"sample_ID": "S1", "HE_ID": "HE_S1.svs", "experiment": "e",
                     "original_cosmx_ID": "S1", "hovernext_dir": str(pinned)})
    p = resolve_sample_paths(row, tmp_path, cosmx_subdir=".", ndpi_subdir="HE_Images",
                             hovernext_root=hn_root)
    assert p.hovernext_dir == pinned


def test_two_checkpoints_under_one_sample_are_reported(tmp_path, capsys):
    """Running lizard and pannuke for one sample must not silently pick one."""
    import pandas as pd
    from sharp.batch import resolve_sample_paths

    hn_root = tmp_path / "hn"
    _hn_output(hn_root / "S1" / "lizard_convnextv2_large" / "HE_S1")
    _hn_output(hn_root / "S1" / "pannuke_convnextv2_tiny_1" / "HE_S1")
    (tmp_path / "HE_Images").mkdir()

    row = pd.Series({"sample_ID": "S1", "HE_ID": "HE_S1.svs",
                     "experiment": "e", "original_cosmx_ID": "S1"})
    p = resolve_sample_paths(row, tmp_path, cosmx_subdir=".", ndpi_subdir="HE_Images",
                             hovernext_root=hn_root)
    out = capsys.readouterr().out
    assert "2 Hover-Next outputs" in out
    assert "hovernext_dir" in out          # tells you how to pin one
    assert p.hovernext_dir is not None


# --------------------------------------------------------------------------- #
# the H&E pixel size has no default
# --------------------------------------------------------------------------- #
def test_run_batch_without_any_pixel_size_fails_before_work(tmp_path):
    """No he_full_mpp argument and no manifest column: stop before running."""
    import pandas as pd
    import pytest
    import sharp.batch as batch

    pd.DataFrame([
        {"sample_ID": "S1", "HE_ID": "a.tif", "experiment": "E",
         "original_cosmx_ID": "S1"},
    ]).to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(ValueError, match="no default"):
        batch.run_batch(manifest_path=tmp_path / "m.csv", root=tmp_path,
                        output_root=tmp_path / "out", dry_run=True, verbose=False)
    assert not (tmp_path / "out").exists()


def test_run_batch_takes_pixel_sizes_from_the_manifest_alone(tmp_path, monkeypatch):
    """A fully filled he_full_mpp column is enough; no argument needed."""
    import pandas as pd
    import sharp.batch as batch

    pd.DataFrame([
        {"sample_ID": "S1", "HE_ID": "a.tif", "experiment": "E",
         "original_cosmx_ID": "S1", "he_full_mpp": 0.5},
        {"sample_ID": "S2", "HE_ID": "b.svs", "experiment": "E",
         "original_cosmx_ID": "S2", "he_full_mpp": 0.3},
    ]).to_csv(tmp_path / "m.csv", index=False)
    (tmp_path / "HE_Images").mkdir()
    for s, he in (("S1", "a.tif"), ("S2", "b.svs")):
        for d in ("CellStatsDir", "RunSummary"):
            (tmp_path / s / d).mkdir(parents=True)
        (tmp_path / "HE_Images" / he).write_bytes(b"x")

    seen = {}
    real_build = batch.build_config

    def spy(paths, **kw):
        seen[paths.sample_id] = kw["he_full_mpp"]
        return real_build(paths, **kw)

    monkeypatch.setattr(batch, "build_config", spy)
    batch.run_batch(
        manifest_path=tmp_path / "m.csv", root=tmp_path,
        cosmx_subdir=".", ndpi_subdir="HE_Images",
        output_root=tmp_path / "out", dry_run=True, verbose=False,
    )
    assert seen == {"S1": 0.5, "S2": 0.3}

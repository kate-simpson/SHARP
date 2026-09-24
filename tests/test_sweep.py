"""Tests for the H&E variant sweep. No real pipeline runs -- run_pipeline is
injected, so these exercise orchestration, isolation, resumption, and metrics.
"""

import numpy as np
import pandas as pd
import pytest

from sharp.config import RegistrationConfig
from sharp.sweep import (
    compare_variants,
    discover_he_variants,
    match_metrics,
    run_he_sweep,
)


# Orchestration tests use dummy byte files and an injected pipeline, so the
# real-file preflight and the declared-pixel-size gate are switched off; both
# have dedicated tests of their own further down.
_NO_GATES = {"preflight": False, "require_declared_mpp": False}


# --------------------------------------------------------------------------- #
# fakes
# --------------------------------------------------------------------------- #
class _FakeInputs:
    def __init__(self, n_cells):
        self.n_cells = n_cells
        self.platform = "xenium"


class _FakeArtifacts:
    def __init__(self, final, n_cells):
        self.final = final
        self.platform_inputs = _FakeInputs(n_cells)


def _final(cell_ids):
    return pd.DataFrame({
        "nucleus_id": [f"hn_{i}" for i in range(len(cell_ids))],
        "cell_ID": cell_ids,
    })


def _touch_he(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b"not a real tiff")
    return p


def _base_cfg(tmp_path, he_full_mpp=0.25):
    from sharp.config import PixelSizes
    return RegistrationConfig(platform="xenium", xenium_dir=tmp_path,
                              out_dir=tmp_path / "unused",
                              pixels=PixelSizes(he_full_mpp=he_full_mpp))


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def test_discover_finds_wsi_files_and_sorts(tmp_path):
    for n in ("b.ome.tif", "a.ome.tif", "c.ndpi", "notes.txt", "x.csv"):
        _touch_he(tmp_path, n)
    found = discover_he_variants(tmp_path)
    assert [p.name for p in found] == ["a.ome.tif", "b.ome.tif", "c.ndpi"]


def test_discover_respects_pattern(tmp_path):
    _touch_he(tmp_path, "1.TENX139_a.ome.tif")
    _touch_he(tmp_path, "2.OTHER_b.ome.tif")
    found = discover_he_variants(tmp_path, pattern="1.TENX139*")
    assert [p.name for p in found] == ["1.TENX139_a.ome.tif"]


def test_discover_rejects_non_directory(tmp_path):
    f = _touch_he(tmp_path, "a.ome.tif")
    with pytest.raises(NotADirectoryError):
        discover_he_variants(f)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def test_metrics_counts_one_to_one_correctly():
    # c1 gets 1 nucleus, c2 gets 3, one nucleus unmatched
    final = _final(["c1", "c2", "c2", "c2", None])
    m = match_metrics(final, n_cells_total=10)
    assert m["n_nuclei"] == 5
    assert m["n_nuclei_matched"] == 4
    assert m["pct_nuclei_matched"] == 80.0
    assert m["n_cells_hit"] == 2
    assert m["pct_cells_hit"] == 20.0
    assert m["n_cells_1to1"] == 1
    assert m["pct_cells_1to1"] == 10.0
    assert m["mean_nuclei_per_hit_cell"] == 2.0


def test_metrics_denominator_is_all_cells_not_just_hit_ones():
    """A high nuclei-matched rate must not hide a low cell coverage rate."""
    final = _final(["c1"] * 100)          # 100 nuclei, all matched, 1 cell
    m = match_metrics(final, n_cells_total=1000)
    assert m["pct_nuclei_matched"] == 100.0
    assert m["pct_cells_hit"] == 0.1
    assert m["pct_cells_1to1"] == 0.0     # that one cell has 100 nuclei


def test_metrics_handles_registration_only_run():
    m = match_metrics(None, n_cells_total=500)
    assert m["n_cells_total"] == 500
    assert m["pct_cells_1to1"] is None


def test_metrics_handles_empty_frame():
    m = match_metrics(pd.DataFrame(), n_cells_total=5)
    assert m["pct_cells_1to1"] is None


# --------------------------------------------------------------------------- #
# sweep orchestration
# --------------------------------------------------------------------------- #
def test_sweep_runs_every_variant_and_writes_results(tmp_path):
    hes = [_touch_he(tmp_path, f"v{i}.ome.tif") for i in range(3)]
    seen = []

    def fake_run(cfg, verbose=False, **kw):
        seen.append(cfg.he_pyramid.name)
        return _FakeArtifacts(_final(["c1", "c2"]), n_cells=4)

    out = tmp_path / "out"
    df = run_he_sweep(_base_cfg(tmp_path), hes, out, run_pipeline_fn=fake_run,
                      verbose=False, **_NO_GATES)
    assert seen == ["v0.ome.tif", "v1.ome.tif", "v2.ome.tif"]
    assert len(df) == 3 and df["ok"].all()
    assert (out / "he_sweep_results.csv").exists()
    assert (df["pct_cells_1to1"] == 50.0).all()


def test_sweep_isolates_failures_and_continues(tmp_path):
    hes = [_touch_he(tmp_path, f"v{i}.ome.tif") for i in range(3)]

    def fake_run(cfg, verbose=False, **kw):
        if cfg.he_pyramid.name == "v1.ome.tif":
            raise RuntimeError("orientation is wrong")
        return _FakeArtifacts(_final(["c1"]), n_cells=2)

    df = run_he_sweep(_base_cfg(tmp_path), hes, tmp_path / "out",
                      run_pipeline_fn=fake_run, verbose=False, **_NO_GATES)
    assert len(df) == 3
    assert list(df["ok"]) == [True, False, True]
    failed = df[~df["ok"]].iloc[0]
    assert "orientation is wrong" in failed["error"]
    assert failed["status"] == "failed"


def test_sweep_can_raise_on_first_error(tmp_path):
    hes = [_touch_he(tmp_path, "v0.ome.tif")]

    def fake_run(cfg, verbose=False, **kw):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run_he_sweep(_base_cfg(tmp_path), hes, tmp_path / "out",
                     run_pipeline_fn=fake_run, verbose=False,
                     continue_on_error=False, **_NO_GATES)
    # partial results still written before the raise
    assert (tmp_path / "out" / "he_sweep_results.csv").exists()


def test_sweep_writes_results_incrementally(tmp_path):
    """A crash mid-sweep must leave the earlier variants on disk."""
    hes = [_touch_he(tmp_path, f"v{i}.ome.tif") for i in range(3)]
    out = tmp_path / "out"
    seen_counts = []

    def fake_run(cfg, verbose=False, **kw):
        rp = out / "he_sweep_results.csv"
        seen_counts.append(len(pd.read_csv(rp)) if rp.exists() else 0)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    run_he_sweep(_base_cfg(tmp_path), hes, out, run_pipeline_fn=fake_run,
                 verbose=False, **_NO_GATES)
    # by the time variant i runs, i previous rows are already on disk
    assert seen_counts == [0, 1, 2]


def test_sweep_skips_completed_variants(tmp_path):
    hes = [_touch_he(tmp_path, "v0.ome.tif"), _touch_he(tmp_path, "v1.ome.tif")]
    out = tmp_path / "out"
    done = out / "v0"
    done.mkdir(parents=True)
    _final(["c1", "c2"]).to_csv(done / "nuclei_to_xenium_matched.csv", index=False)

    ran = []

    def fake_run(cfg, verbose=False, **kw):
        ran.append(cfg.he_pyramid.name)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    df = run_he_sweep(_base_cfg(tmp_path), hes, out, run_pipeline_fn=fake_run,
                      verbose=False, **_NO_GATES)
    assert ran == ["v1.ome.tif"]
    assert list(df["status"]) == ["skipped", "done"]


def test_sweep_can_be_forced_to_redo(tmp_path):
    hes = [_touch_he(tmp_path, "v0.ome.tif")]
    out = tmp_path / "out"
    (out / "v0").mkdir(parents=True)
    _final(["c1"]).to_csv(out / "v0" / "nuclei_to_xenium_matched.csv", index=False)
    ran = []

    def fake_run(cfg, verbose=False, **kw):
        ran.append(cfg.he_pyramid.name)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    run_he_sweep(_base_cfg(tmp_path), hes, out, run_pipeline_fn=fake_run,
                 verbose=False, skip_existing=False, **_NO_GATES)
    assert ran == ["v0.ome.tif"]


def test_sweep_rejects_empty_variant_list(tmp_path):
    with pytest.raises(ValueError, match="nothing to sweep"):
        run_he_sweep(_base_cfg(tmp_path), [], tmp_path / "out", verbose=False)


# --------------------------------------------------------------------------- #
# per-variant config isolation
# --------------------------------------------------------------------------- #
def test_each_variant_gets_its_own_out_dir_and_base_is_untouched(tmp_path):
    hes = [_touch_he(tmp_path, f"v{i}.ome.tif") for i in range(2)]
    base = _base_cfg(tmp_path)
    base_he, base_out = base.he_pyramid, base.out_dir
    seen = []

    def fake_run(cfg, verbose=False, **kw):
        seen.append((cfg.he_pyramid.name, cfg.out_dir.name))
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    run_he_sweep(base, hes, tmp_path / "out", run_pipeline_fn=fake_run,
                 verbose=False, **_NO_GATES)
    assert seen == [("v0.ome.tif", "v0"), ("v1.ome.tif", "v1")]
    # the template config must not be mutated by the sweep
    assert base.he_pyramid == base_he and base.out_dir == base_out


def test_pixel_size_does_not_leak_between_variants(tmp_path, monkeypatch):
    """Each variant must use its OWN declared mpp, not the previous one's."""
    from pathlib import Path

    import sharp.sweep as sweep_mod

    hes = [_touch_he(tmp_path, "v0.ome.tif"), _touch_he(tmp_path, "v1.ome.tif")]
    declared = {"v0.ome.tif": 0.2738, "v1.ome.tif": 0.5000}
    monkeypatch.setattr(sweep_mod, "read_he_pixel_size",
                        lambda p: declared[Path(p).name])

    seen = []

    def fake_run(cfg, verbose=False, **kw):
        seen.append(cfg.pixels.he_full_mpp)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    base = _base_cfg(tmp_path)
    original = base.pixels.he_full_mpp
    run_he_sweep(base, hes, tmp_path / "out", run_pipeline_fn=fake_run,
                 verbose=False, preflight=False)
    assert seen == [0.2738, 0.5000]
    assert base.pixels.he_full_mpp == original   # template untouched


def test_auto_he_mpp_can_be_disabled(tmp_path, monkeypatch):
    import sharp.sweep as sweep_mod
    monkeypatch.setattr(sweep_mod, "read_he_pixel_size", lambda p: 0.9999)
    hes = [_touch_he(tmp_path, "v0.ome.tif")]
    seen = []

    def fake_run(cfg, verbose=False, **kw):
        seen.append(cfg.pixels.he_full_mpp)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    base = _base_cfg(tmp_path)
    base.pixels.he_full_mpp = 0.2274
    run_he_sweep(base, hes, tmp_path / "out", run_pipeline_fn=fake_run,
                 verbose=False, auto_he_mpp=False, preflight=False)
    assert seen == [0.2274]


def test_hovernext_config_retargeted_per_variant(tmp_path):
    from sharp.hovernext import HoverNextConfig

    hes = [_touch_he(tmp_path, f"v{i}.ome.tif") for i in range(2)]
    base = _base_cfg(tmp_path)
    base.hovernext = HoverNextConfig(
        repo_dir=tmp_path / "repo", input_slide=hes[0],
        output_root=tmp_path / "hn",
    )
    seen = []

    def fake_run(cfg, verbose=False, **kw):
        seen.append(cfg.hovernext.input_slide.name)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    run_he_sweep(base, hes, tmp_path / "out", run_pipeline_fn=fake_run,
                 verbose=False, **_NO_GATES)
    assert seen == ["v0.ome.tif", "v1.ome.tif"]
    # template's HoverNextConfig not mutated
    assert base.hovernext.input_slide.name == "v0.ome.tif"


# --------------------------------------------------------------------------- #
# comparison
# --------------------------------------------------------------------------- #
def test_compare_ranks_and_deltas():
    df = pd.DataFrame({
        "he_name": ["a", "b", "c"],
        "ok": [True, True, True],
        "pct_cells_1to1": [50.0, 70.0, 60.0],
        "pct_nuclei_matched": [80.0, 90.0, 85.0],
        "pct_cells_hit": [55.0, 75.0, 65.0],
    })
    ranked = compare_variants(df, baseline="a")
    assert list(ranked["he_name"]) == ["b", "c", "a"]
    assert list(ranked["delta_vs_baseline"]) == [20.0, 10.0, 0.0]


def test_compare_excludes_failed_runs():
    df = pd.DataFrame({
        "he_name": ["a", "b"],
        "ok": [True, False],
        "pct_cells_1to1": [50.0, None],
    })
    assert list(compare_variants(df)["he_name"]) == ["a"]


def test_compare_rejects_unknown_baseline():
    df = pd.DataFrame({"he_name": ["a"], "ok": [True], "pct_cells_1to1": [50.0]})
    with pytest.raises(ValueError, match="baseline"):
        compare_variants(df, baseline="zzz")


# --------------------------------------------------------------------------- #
# preflight: unreadable files must be caught before any work happens
# --------------------------------------------------------------------------- #
def test_unreadable_variants_are_skipped_without_running(tmp_path):
    """A folder of unreadable files must not burn setup time on each one."""
    good = _touch_he(tmp_path, "good.ome.tif")
    bad = _touch_he(tmp_path, "bad.ome.tif")
    ran = []

    def fake_run(cfg, verbose=False, **kw):
        ran.append(cfg.he_pyramid.name)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    import sharp.sweep as sweep_mod
    from sharp.probe import HEProbe

    def fake_probe(paths):
        out = []
        for p in paths:
            pr = HEProbe(path=str(p), name=p.name, exists=True, size_bytes=10)
            pr.tiff_ok = p.name == "good.ome.tif"
            if not pr.tiff_ok:
                pr.cloud_placeholder = True
            out.append(pr)
        return out

    orig = sweep_mod.probe_he_files
    sweep_mod.probe_he_files = fake_probe
    try:
        df = run_he_sweep(_base_cfg(tmp_path), [good, bad], tmp_path / "out",
                          run_pipeline_fn=fake_run, verbose=False,
                          auto_he_mpp=False)
    finally:
        sweep_mod.probe_he_files = orig

    assert ran == ["good.ome.tif"]
    row = df[df["he_name"] == "bad.ome.tif"].iloc[0]
    assert row["status"] == "unreadable"
    assert "cloud placeholder" in row["error"]


def test_variant_without_declared_mpp_is_skipped_by_default(tmp_path, monkeypatch):
    """Silently registering at a default pixel size is worse than skipping."""
    import sharp.sweep as sweep_mod

    hes = [_touch_he(tmp_path, "v0.ome.tif")]
    monkeypatch.setattr(sweep_mod, "read_he_pixel_size", lambda p: None)
    ran = []

    def fake_run(cfg, verbose=False, **kw):
        ran.append(cfg.he_pyramid.name)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    df = run_he_sweep(_base_cfg(tmp_path), hes, tmp_path / "out",
                      run_pipeline_fn=fake_run, verbose=False, preflight=False)
    assert ran == []
    assert df.iloc[0]["status"] == "no_pixel_size"
    assert "rescales every coordinate" in df.iloc[0]["error"]


def test_undeclared_mpp_can_be_allowed_explicitly(tmp_path, monkeypatch):
    import sharp.sweep as sweep_mod

    hes = [_touch_he(tmp_path, "v0.ome.tif")]
    monkeypatch.setattr(sweep_mod, "read_he_pixel_size", lambda p: None)
    ran = []

    def fake_run(cfg, verbose=False, **kw):
        ran.append(cfg.pixels.he_full_mpp)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    base = _base_cfg(tmp_path)
    base.pixels.he_full_mpp = 0.2738
    run_he_sweep(base, hes, tmp_path / "out", run_pipeline_fn=fake_run,
                 verbose=False, preflight=False, require_declared_mpp=False)
    assert ran == [0.2738]


# --------------------------------------------------------------------------- #
# probe
# --------------------------------------------------------------------------- #
def test_probe_flags_missing_file(tmp_path):
    from sharp.probe import probe_he_file

    pr = probe_he_file(tmp_path / "nope.ome.tif")
    assert not pr.ok and not pr.exists
    assert "does not exist" in pr.diagnosis()


def test_probe_flags_zero_byte_file(tmp_path):
    from sharp.probe import probe_he_file

    p = tmp_path / "empty.ome.tif"
    p.write_bytes(b"")
    pr = probe_he_file(p)
    assert not pr.ok and pr.size_bytes == 0
    assert "zero bytes" in pr.diagnosis()


def test_probe_flags_non_tiff(tmp_path):
    from sharp.probe import probe_he_file

    p = tmp_path / "junk.ome.tif"
    p.write_bytes(b"this is definitely not a tiff file")
    pr = probe_he_file(p)
    assert pr.raw_read_ok and not pr.tiff_ok
    assert "not a readable TIFF" in pr.diagnosis()


def test_probe_accepts_real_tiff(tmp_path):
    import numpy as np
    import tifffile
    from sharp.probe import probe_he_file, probe_report

    p = tmp_path / "real.ome.tif"
    tifffile.imwrite(p, np.zeros((64, 64), dtype=np.uint8), ome=True,
                     metadata={"PhysicalSizeX": 0.25, "PhysicalSizeY": 0.25})
    pr = probe_he_file(p)
    assert pr.ok and pr.tiff_ok and pr.n_levels == 1
    assert pr.declared_mpp == pytest.approx(0.25)
    assert "readable" in probe_report([pr])


# --------------------------------------------------------------------------- #
# per-file pixel-size overrides (resampled variants)
# --------------------------------------------------------------------------- #
def test_mpp_override_beats_file_metadata(tmp_path, monkeypatch):
    import sharp.sweep as sweep_mod

    hes = [_touch_he(tmp_path, "8a.Downsample_10.ome.tif")]
    monkeypatch.setattr(sweep_mod, "read_he_pixel_size", lambda p: 0.2737)
    seen = []

    def fake_run(cfg, verbose=False, **kw):
        seen.append(cfg.pixels.he_full_mpp)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    run_he_sweep(_base_cfg(tmp_path), hes, tmp_path / "out",
                 run_pipeline_fn=fake_run, verbose=False, preflight=False,
                 he_mpp_overrides={"8a.Downsample_10.ome.tif": 2.737})
    assert seen == [2.737]


def test_mpp_override_rescues_file_with_no_metadata(tmp_path, monkeypatch):
    """An override must satisfy the require_declared_mpp gate."""
    import sharp.sweep as sweep_mod

    hes = [_touch_he(tmp_path, "noisy.tif")]
    monkeypatch.setattr(sweep_mod, "read_he_pixel_size", lambda p: None)
    seen = []

    def fake_run(cfg, verbose=False, **kw):
        seen.append(cfg.pixels.he_full_mpp)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    df = run_he_sweep(_base_cfg(tmp_path), hes, tmp_path / "out",
                      run_pipeline_fn=fake_run, verbose=False, preflight=False,
                      he_mpp_overrides={"noisy.tif": 0.2737})
    assert seen == [0.2737]
    assert df.iloc[0]["status"] == "done"


def test_override_only_applies_to_named_file(tmp_path, monkeypatch):
    import sharp.sweep as sweep_mod

    hes = [_touch_he(tmp_path, "a.tif"), _touch_he(tmp_path, "b.tif")]
    monkeypatch.setattr(sweep_mod, "read_he_pixel_size", lambda p: 0.2737)
    seen = []

    def fake_run(cfg, verbose=False, **kw):
        seen.append(cfg.pixels.he_full_mpp)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    run_he_sweep(_base_cfg(tmp_path), hes, tmp_path / "out",
                 run_pipeline_fn=fake_run, verbose=False, preflight=False,
                 he_mpp_overrides={"a.tif": 9.9})
    assert seen == [9.9, 0.2737]


# --------------------------------------------------------------------------- #
# ceiling metrics
# --------------------------------------------------------------------------- #
def test_ceiling_reflects_nucleus_shortfall():
    """Fewer nuclei than cells caps pct_cells_hit regardless of registration."""
    final = _final([f"c{i}" for i in range(680)])   # 680 nuclei, all 1:1
    m = match_metrics(final, n_cells_total=1000)
    assert m["pct_cells_reachable"] == 68.0
    assert m["pct_cells_hit"] == 68.0
    assert m["pct_of_ceiling"] == 100.0            # perfect given what it had


def test_ceiling_caps_at_100_when_nuclei_outnumber_cells():
    final = _final([f"c{i % 50}" for i in range(500)])
    m = match_metrics(final, n_cells_total=50)
    assert m["pct_cells_reachable"] == 100.0


def test_pct_of_ceiling_below_100_when_matching_is_imperfect():
    final = _final([f"c{i}" for i in range(500)] + [None] * 180)
    m = match_metrics(final, n_cells_total=1000)
    assert m["pct_cells_reachable"] == 68.0        # 680 nuclei / 1000 cells
    assert m["pct_cells_hit"] == 50.0
    assert m["pct_of_ceiling"] == pytest.approx(73.53, abs=0.01)


def test_variant_skipped_when_no_pixel_size_anywhere(tmp_path, monkeypatch):
    """File declares none and the base config has none: skip, never guess."""
    import sharp.sweep as sweep_mod
    monkeypatch.setattr(sweep_mod, "read_he_pixel_size", lambda p: None)
    hes = [_touch_he(tmp_path, "v0.ome.tif")]
    ran = []

    def fake_run(cfg, verbose=False, **kw):
        ran.append(cfg)
        return _FakeArtifacts(_final(["c1"]), n_cells=1)

    base = _base_cfg(tmp_path, he_full_mpp=None)
    assert base.pixels.he_full_mpp is None
    df = run_he_sweep(base, hes, tmp_path / "out", run_pipeline_fn=fake_run,
                      verbose=False, preflight=False, require_declared_mpp=False)
    assert ran == []
    assert df["status"].tolist() == ["no_pixel_size"]


# --------------------------------------------------------------------------- #
# cell-side ceiling and denominators
# --------------------------------------------------------------------------- #
def test_ceiling_compares_cells_with_exactly_one_nucleus():
    from sharp.sweep import match_metrics
    m = match_metrics(_final(["A", "A", "B", "C"]), n_cells_total=10, n_nuclei_reachable=4)
    assert m["pct_cells_hit"] == 30.0 and m["pct_cells_1to1"] == 20.0
    assert m["pct_cells_reachable"] == 40.0
    assert m["pct_of_ceiling"] == 50.0            # 20 of 40, not 30 of 40


def test_cell_side_rates_unset_without_a_cell_count():
    from sharp.sweep import match_metrics
    m = match_metrics(_final(["A", "B"]), n_cells_total=None)
    assert m["pct_cells_1to1"] is None and m["pct_of_ceiling"] is None
    assert m["n_cells_1to1"] == 2


def _never(cfg, **kw):
    raise AssertionError("this variant should have been skipped")


def test_resumed_variant_takes_its_cell_count_from_the_manifest(tmp_path):
    import json
    hes = [_touch_he(tmp_path, "v0.ome.tif")]
    done = tmp_path / "out" / "v0"
    done.mkdir(parents=True)
    _final(["A", "A", "B", "C"]).to_csv(done / "nuclei_to_xenium_matched.csv", index=False)
    (done / "pipeline_manifest.json").write_text(json.dumps({"matching_quality": {
        "n_cells": 10, "n_nuclei_in_footprint": 4, "pct_1to1": 50.0}}))
    df = run_he_sweep(_base_cfg(tmp_path), hes, tmp_path / "out",
                      run_pipeline_fn=_never, verbose=False, **_NO_GATES)
    row = df.iloc[0]
    assert row["status"] == "skipped"
    assert row["pct_cells_1to1"] == 20.0          # 2 of 10 cells, not 2 of 3 matched
    assert row["pct_nuclei_1to1_in_footprint"] == 50.0


def test_resumed_variant_without_a_recorded_count_leaves_cell_rates_unset(tmp_path):
    hes = [_touch_he(tmp_path, "v0.ome.tif")]
    done = tmp_path / "out" / "v0"
    done.mkdir(parents=True)
    _final(["A", "B"]).to_csv(done / "nuclei_to_xenium_matched.csv", index=False)
    df = run_he_sweep(_base_cfg(tmp_path), hes, tmp_path / "out",
                      run_pipeline_fn=_never, verbose=False, **_NO_GATES)
    assert pd.isna(df.iloc[0]["pct_cells_1to1"])


def test_sweep_prefers_the_runs_own_footprint_numbers(tmp_path):
    hes = [_touch_he(tmp_path, "v0.ome.tif")]
    art = _FakeArtifacts(_final(["A", "A", "B", "C"]), n_cells=999)   # whole-slide count
    art.matching_quality = {"n_cells": 10, "n_nuclei_in_footprint": 4, "pct_1to1": 50.0}
    df = run_he_sweep(_base_cfg(tmp_path), hes, tmp_path / "out",
                      run_pipeline_fn=lambda cfg, **kw: art, verbose=False, **_NO_GATES)
    row = df.iloc[0]
    assert row["pct_cells_1to1"] == 20.0 and row["pct_of_ceiling"] == 50.0
    assert row["pct_nuclei_1to1_in_footprint"] == 50.0

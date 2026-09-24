"""End to end on a small synthetic section, with real ANTs registration.

Image loading is replaced by in-memory arrays (the loaders have tests of their
own). Everything from the common canvas onward runs for real: registration,
centroid warping, label reading, metadata join, the matching-quality metrics,
the QC files, the manifest, and transform reuse on a second run.
"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

pytest.importorskip("ants")

import sharp.pipeline as pipeline_mod
from sharp import PixelSizes, RegistrationConfig, run_pipeline
from sharp.io_images import HEImages
from sharp.labels import LookupDecoder, SzudzikDecoder
from sharp.pairing import pair_szudzik
from sharp.platforms import PlatformInputs

H = W = 320
SHIFT = (4, -3)   # (rows, cols): where the H&E sits relative to the nuclear stain
HALF = 5          # cells are 11 x 11 px squares centred on their nucleus


def _centres(seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W]
    tissue = ((yy - 160) / 120.0) ** 2 + ((xx - 160) / 100.0) ** 2 <= 1.0
    pts = []
    for r in range(20, H - 20, 18):
        for c in range(20, W - 20, 18):
            rr, cc = r + int(rng.integers(-3, 4)), c + int(rng.integers(-3, 4))
            if tissue[rr, cc]:
                pts.append((rr, cc))
    return tissue, np.array(pts)


def _image(tissue, pts, shift=(0, 0), seed=1):
    """Nuclei on a textured stroma over a noisy background -- the structure the
    package's tissue masks are built for. (A flat plateau with sparse spots
    makes them isolate the spots, and the translation seed lands in a corner.)"""
    rng = np.random.default_rng(seed)
    nuc = np.zeros((H, W), np.float32)
    nuc[pts[:, 0] + shift[0], pts[:, 1] + shift[1]] = 1.0
    nuc = ndi.gaussian_filter(nuc, 2.5)
    nuc /= nuc.max()
    stroma = ndi.gaussian_filter(rng.random((H, W)).astype(np.float32), 3)
    stroma = (stroma - stroma.min()) / np.ptp(stroma)
    t = np.roll(tissue, shift, axis=(0, 1)).astype(np.float32)
    img = t * (0.25 + 0.2 * stroma + 0.7 * nuc) + 0.03 * rng.random((H, W)).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32)


def _setup(tmp_path, monkeypatch, platform):
    tissue, pts = _centres()
    dna, hema = _image(tissue, pts), _image(tissue, pts, SHIFT, seed=2)
    n = len(pts)
    celltype = np.where(np.arange(n) % 3 == 0, "Immune", "Epithelial")
    if platform == "xenium":
        values = np.arange(1, n + 1)
        decoder = LookupDecoder({int(v): f"cell_{v}" for v in values})
    else:
        fov = 1 + (pts[:, 1] >= W // 2).astype(np.int64)
        local = np.zeros(n, np.int64)
        for f in (1, 2):
            local[fov == f] = np.arange(1, int((fov == f).sum()) + 1)
        values = pair_szudzik(fov, local).astype(np.int64)
        decoder = SzudzikDecoder(slide_id=1)
    labels = np.zeros((H, W), np.int64)
    for v, (r, c) in zip(values, pts):
        labels[r - HALF:r + HALF + 1, c - HALF:c + HALF + 1] = v

    def fake_platform(config, **kw):
        return PlatformInputs(dna=dna.copy(), labels=labels.copy(), decoder=decoder,
                              level_used=0, src_mpp=1.0, platform=platform, extra={})

    def fake_he(*a, **k):
        rgb = (255 * (1 - 0.6 * np.repeat(hema[..., None], 3, axis=2))).astype(np.uint8)
        return HEImages(rgb_oriented=rgb, hematoxylin=hema.copy(), src_mpp=1.0,
                        level_used=0, oriented_shape=rgb.shape)

    monkeypatch.setattr(pipeline_mod, "load_platform", fake_platform)
    monkeypatch.setattr(pipeline_mod, "load_he", fake_he)

    # nuclei: a points table in full-resolution H&E pixels (the H&E frame here)
    pts_he = pts + np.array(SHIFT)
    csv = tmp_path / "centroids.csv"
    pd.DataFrame({"x": pts_he[:, 1].astype(float), "y": pts_he[:, 0].astype(float),
                  "cell_class": np.where(np.arange(n) % 3 == 0, "lymphocyte", "epithelial"),
                  }).to_csv(csv, index=False)

    if platform == "xenium":
        xdir = tmp_path / "xenium"
        xdir.mkdir()
        pd.DataFrame({"cell_id": [f"cell_{v}" for v in values],
                      "predicted_celltype": celltype, "cell_area": 121.0}
                     ).to_csv(xdir / "cells.csv.gz", index=False)
        extra = dict(platform="xenium", xenium_dir=xdir)
    else:
        meta = tmp_path / "meta.csv"
        pd.DataFrame({"cell_ID": [f"c_1_{f}_{c}" for f, c in zip(fov, local)],
                      "fov": fov, "sample": np.where(fov == 1, "A", "B"),
                      "predicted_celltype": celltype}).to_csv(meta, index=False)
        extra = dict(platform="cosmx", cosmx_zarr_dna=tmp_path / "DNA",
                     cosmx_zarr_labels=tmp_path / "labels", meta_path=meta, slide_id=1)

    def config():
        return RegistrationConfig(
            he_pyramid=tmp_path / "he.ome.tif", out_dir=tmp_path / "out",
            annotation_source="points", points_path=csv, points_class_col="cell_class",
            pixels=PixelSizes(he_full_mpp=1.0, he_pyramid_downsample=4, work_mpp=1.0),
            he_rot90_k=0, he_fliplr=False, reuse_transforms=True, **extra,
        )

    return SimpleNamespace(config=config, n_cells=n, out=tmp_path / "out")


@pytest.mark.parametrize("platform", ["xenium", "cosmx"])
def test_run_writes_the_protocol_outputs_and_scores(tmp_path, monkeypatch, platform):
    s = _setup(tmp_path, monkeypatch, platform)
    art = run_pipeline(s.config(), show_plots=False, save_overlays=False)

    expected = [
        f"nuclei_to_{platform}_matched.csv", "pipeline_manifest.json",
        "alignment_quality.json", "qc_random_patches.pdf", "qc_orientation.png",
        "qc_overlay_rigid.png", "qc_overlay_affine.png", "qc_overlay_syn.png",
        "qc_centroids_on_tissue.png", f"qc_{platform}_cell_composition.csv",
        "qc_class_vs_celltype_crosstab.csv",
    ]
    if platform == "cosmx":
        expected += ["qc_fov_panels.png", "qc_per_sample_match_summary.csv"]
    missing = [f for f in expected if not (s.out / f).exists()]
    assert not missing, missing
    assert (s.out / "transforms").is_dir() and (s.out / "work_canvases").is_dir()
    assert not (s.out / "qc_random_fov_patches.pdf").exists()

    mq = art.matching_quality
    assert mq is not None, "matching quality was not computed"
    assert mq["n_cells"] == s.n_cells
    assert mq["frac_nuclei_in_footprint"] > 0.99
    assert mq["pct_1to1"] > 90
    assert mq["pct_cells_1to1"] > 90 and mq["pct_of_ceiling"] > 90

    offsets = {r["offset_um"]: r["pct_1to1"] for r in mq["induced_offset"]}
    assert offsets[2.0] > 0.9 * offsets[0.0]         # stable at 2 um
    assert offsets[10.0] < 0.5 * offsets[0.0]        # substantial fall by 10 um

    dist = mq["centroid_distance"]
    if platform == "xenium":                         # nucleus boundaries by default
        assert dist["reference"] == "nucleus"
        assert dist["mean_cell_diameter_source"] == "metadata cell_area"
    else:
        assert dist["reference"] == "cell"
        assert dist["mean_cell_diameter_source"] == "whole-cell label raster"
    assert dist["threshold_um"] == pytest.approx(6.2, abs=0.1)   # 11 x 11 px cells
    assert dist["median_um"] < 1.5
    assert dist["frac_within_threshold"] > 0.99
    assert not mq["centroid_frame_check"]["suspicious"]

    manifest = json.loads((s.out / "pipeline_manifest.json").read_text())
    assert manifest["matching_quality"]["pct_1to1"] == mq["pct_1to1"]
    ns = manifest["nuclei_summary"]
    assert ns["n_detected"] == s.n_cells and ns["pct_recovered_of_in_bounds"] > 95
    ellipse_mm2 = np.pi * 120 * 100 / 1e6           # the tissue, at 1 um/px
    assert ns["nuclei_per_mm2_of_he_tissue"] == pytest.approx(s.n_cells / ellipse_mm2, rel=0.1)
    assert set(manifest["alignment_quality"]) == {"rigid", "affine", "syn"}
    assert manifest["tissue_coverage_ratio"] == pytest.approx(1.0, abs=0.1)

    ct = pd.read_csv(s.out / "qc_class_vs_celltype_crosstab.csv", index_col=0)
    assert ct.loc["lymphocyte", "Immune"] > 0 and ct.loc["epithelial", "Epithelial"] > 0
    if platform == "cosmx":
        summ = pd.read_csv(s.out / "qc_per_sample_match_summary.csv")
        assert set(summ["sample"]) == {"A", "B"}


def test_second_run_reuses_transforms_and_keeps_every_stage_score(tmp_path, monkeypatch):
    s = _setup(tmp_path, monkeypatch, "xenium")
    first = run_pipeline(s.config(), show_plots=False, save_overlays=False)
    first_scores = json.loads((s.out / "alignment_quality.json").read_text())

    def no_registration(*a, **k):
        raise AssertionError("the saved transforms should have been reused")

    monkeypatch.setattr(pipeline_mod, "register", no_registration)
    second = run_pipeline(s.config(), show_plots=False, save_overlays=False)

    scores = json.loads((s.out / "alignment_quality.json").read_text())
    assert set(scores) == {"rigid", "affine", "syn"}      # not SyN only
    for stage in scores:
        assert scores[stage]["nmi"] == pytest.approx(first_scores[stage]["nmi"], rel=1e-2)
    assert second.matching_quality["pct_1to1"] == pytest.approx(
        first.matching_quality["pct_1to1"], abs=0.5)


def test_crop_bounds_are_in_the_he_frame_and_round_trip(tmp_path, monkeypatch):
    """The suggested he_crop box is the capture footprint carried into the
    H&E's frame (offset by the registration, here SHIFT), and a re-run cropped
    to it still matches."""
    import dataclasses
    from sharp.alignment_qc import capture_footprint, footprint_bounds, he_crop_bounds_from_run

    s = _setup(tmp_path, monkeypatch, "xenium")
    art = run_pipeline(s.config(), show_plots=False, save_overlays=False)
    r0, r1, c0, c1 = footprint_bounds(capture_footprint(art.dna_work))   # fixed frame
    b = he_crop_bounds_from_run(art, pad_frac=0.0)
    expected = (r0 + SHIFT[0], r1 + SHIFT[0], c0 + SHIFT[1], c1 + SHIFT[1])
    assert all(abs(g - e) <= 1 for g, e in zip(b, expected)), (b, expected)

    cropped = dataclasses.replace(s.config(), he_crop=he_crop_bounds_from_run(art),
                                  out_dir=tmp_path / "out_cropped")
    again = run_pipeline(cropped, show_plots=False, save_overlays=False)
    assert again.matching_quality["pct_1to1"] > 90


def test_reference_tool_writes_the_deposit_files(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tools" / "make_reference_outputs.py"
    spec = importlib.util.spec_from_file_location("make_reference_outputs", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    s = _setup(tmp_path, monkeypatch, "xenium")
    run_pipeline(s.config(), show_plots=False, save_overlays=False)
    dest = tmp_path / "xenium_reference_out"
    summary = tool.collect_one(s.out, dest, env={"sharp": "test"})
    assert sorted(p.name for p in dest.iterdir()) == [
        "alignment_quality.json", "pipeline_manifest.json", "reference_run.json"]
    assert summary["pct_recovered_of_in_bounds"] > 95
    assert summary["nuclei_per_mm2_of_he_tissue"] > 0
    assert summary["pct_1to1_in_footprint"] > 90
    assert summary["platform"] == "xenium" and summary["run_minutes"] is not None
    with pytest.raises(FileNotFoundError):
        tool.collect_one(tmp_path / "not_a_run", dest, env={"sharp": "test"})
    assert json.loads((dest / "reference_run.json").read_text())["environment"] == {"sharp": "test"}
    env = tool.environment()
    assert env["cpu_cores"] and env["python"] and "numpy" in env["packages"]


def test_affine_only_stores_the_affine_as_syn_and_a_syn_run_does_not_reuse_it(
        tmp_path, monkeypatch):
    import dataclasses
    import filecmp
    import sharp.registration as R

    types = []
    real_ants_registration = R.ants.registration

    def recording(*a, **kw):
        types.append(kw.get("type_of_transform"))
        return real_ants_registration(*a, **kw)

    monkeypatch.setattr(R.ants, "registration", recording)
    s = _setup(tmp_path, monkeypatch, "xenium")
    with pytest.warns(UserWarning, match="SyN, the final step"):
        cfg = dataclasses.replace(s.config(), affine_only=True)
    art = run_pipeline(cfg, show_plots=False, save_overlays=False)

    assert "SyNOnly" not in types and len(types) == 2          # rigid, affine
    for f in ("qc_overlay_rigid.png", "qc_overlay_affine.png", "qc_overlay_syn.png",
              "qc_random_patches.pdf", "qc_centroids_on_tissue.png"):
        assert (s.out / f).exists(), f
    scores = json.loads((s.out / "alignment_quality.json").read_text())
    assert scores["syn"] == scores["affine"]
    manifest = json.loads((s.out / "pipeline_manifest.json").read_text())
    assert manifest["AFFINE_ONLY"] is True
    tf = manifest["ants_transforms"]
    assert len(tf["syn_fwd"]) == len(tf["affine_fwd"])
    assert all(filecmp.cmp(a, b, shallow=False)
               for a, b in zip(tf["syn_fwd"], tf["affine_fwd"]))    # saved again as syn
    assert art.matching_quality["pct_1to1"] > 90

    # Switching SyN back on must register afresh, not reuse the affine-only files.
    calls = []
    real_register = pipeline_mod.register

    def counting(*a, **kw):
        calls.append(kw.get("affine_only"))
        return real_register(*a, **kw)

    monkeypatch.setattr(pipeline_mod, "register", counting)
    types.clear()
    run_pipeline(s.config(), show_plots=False, save_overlays=False)
    assert calls == [False] and "SyNOnly" in types
    manifest = json.loads((s.out / "pipeline_manifest.json").read_text())
    assert manifest["AFFINE_ONLY"] is False
    assert any(p.endswith(".nii.gz") for p in manifest["ants_transforms"]["syn_fwd"])


def test_report_dice_false_leaves_dice_out_of_the_saved_scores(tmp_path, monkeypatch):
    import dataclasses

    s = _setup(tmp_path, monkeypatch, "xenium")
    run_pipeline(dataclasses.replace(s.config(), report_dice=False),
                 show_plots=False, save_overlays=False)
    scores = json.loads((s.out / "alignment_quality.json").read_text())
    assert set(scores) == {"rigid", "affine", "syn"}
    for stage in scores.values():
        assert stage["dice"] is None and stage["iou"] is None
        assert stage["nmi"] is not None and stage["edge_correlation"] is not None
    manifest = json.loads((s.out / "pipeline_manifest.json").read_text())
    assert manifest["REPORT_DICE"] is False

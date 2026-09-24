"""Tests for plot generation (headless) and FOV selection."""

import matplotlib
matplotlib.use("Agg")  # headless backend for tests

import numpy as np

from sharp import plots
from sharp.pairing import pair_szudzik
from sharp.pipeline import _default_fovs


def _labels_with_fovs(fovs):
    labels = np.zeros((300, 300), dtype=np.uint32)
    step = 300 // (len(fovs) + 1)
    for i, fov in enumerate(fovs):
        y = (i + 1) * step - 20
        labels[y:y + 30, y:y + 30] = int(pair_szudzik(np.array([fov]), np.array([1]))[0])
    return labels


def test_plots_save_png(tmp_path):
    dna = np.random.rand(200, 200).astype("float32")
    he = (np.random.rand(200, 200, 3) * 255).astype("uint8")
    h = np.random.rand(200, 200).astype("float32")

    plots.plot_orientation_check(dna, he, out_path=tmp_path / "o.png", show=False)
    plots.plot_registration_stage(dna, h, "SYN", out_path=tmp_path / "r.png", show=False)
    xs = np.random.rand(500) * 200
    ys = np.random.rand(500) * 200
    plots.plot_centroids_over_tissue(h, xs, ys, out_path=tmp_path / "c.png", show=False)

    for name in ("o.png", "r.png", "c.png"):
        assert (tmp_path / name).exists()


def test_fov_panels_and_label_map(tmp_path):
    labels = _labels_with_fovs([3, 7])
    dna = np.random.rand(300, 300).astype("float32")
    h = np.random.rand(300, 300).astype("float32")
    l2f = plots.build_label_to_fov(labels)
    assert set(l2f.values()) == {3, 7}
    plots.plot_fov_panels(
        dna, h, labels, fovs_to_show=[3, 7], label_to_fov=l2f,
        out_path=tmp_path / "f.png", show=False,
    )
    assert (tmp_path / "f.png").exists()


def test_default_fovs_picks_existing():
    labels = _labels_with_fovs([2, 5, 9])
    fovs = _default_fovs(labels, n=6)
    assert set(fovs) <= {2, 5, 9}
    assert len(fovs) == 3


def test_default_fovs_empty():
    labels = np.zeros((50, 50), dtype=np.uint32)
    assert _default_fovs(labels) == []

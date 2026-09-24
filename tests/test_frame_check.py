"""check_centroid_frame: full-resolution centroids pass; scaled or misplaced ones don't."""
import warnings

import numpy as np
import pytest

from sharp import check_centroid_frame


def _tissue(H=400, W=500):
    """An ellipse in the left half, so a left-right mirror lands off tissue."""
    yy, xx = np.mgrid[:H, :W]
    h = np.zeros((H, W), np.float32)
    h[((yy - 200) / 150.0) ** 2 + ((xx - 130) / 100.0) ** 2 <= 1] = 0.5
    return h


def _points(h, n=3000, seed=0):
    rng = np.random.default_rng(seed)
    ys, xs = np.nonzero(h > 0)
    i = rng.choice(ys.size, n, replace=False)
    return xs[i] + rng.random(n) - 0.5, ys[i] + rng.random(n) - 0.5


def test_full_resolution_centroids_pass():
    h = _tissue()
    x, y = _points(h)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = check_centroid_frame(h, x, y)
    assert not c.suspicious and c.message == ""
    assert c.frac_on_tissue > 0.95
    assert 0.9 < c.extent_ratio_x < 1.1 and 0.9 < c.extent_ratio_y < 1.1
    assert c.tissue_area_px == pytest.approx(int((h > 0).sum()), rel=0.01)


def test_pyramid_level_coordinates_are_flagged():
    h = _tissue()
    x, y = _points(h)
    with pytest.warns(UserWarning, match="consistent fraction"):
        c = check_centroid_frame(h, x / 4, y / 4)
    assert c.suspicious
    assert c.extent_ratio_x < 0.35 and c.extent_ratio_y < 0.35


def test_centroids_off_tissue_are_flagged():
    h = _tissue()
    x, y = _points(h)
    c = check_centroid_frame(h, h.shape[1] - 1 - x, y, warn=False)   # a wrong flip
    assert c.suspicious and c.frac_on_tissue < 0.05
    assert "land on H&E tissue" in c.message

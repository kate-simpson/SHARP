"""warp_centroids fails with a diagnosis, not an IndexError."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("ants")

import sharp.points as points
from sharp import warp_centroids


def _nuclei(n=5):
    return pd.DataFrame({"x": np.arange(n, dtype=float) * 3 + 5, "y": np.full(n, 10.0),
                         "hovernext_id": [f"n{i}" for i in range(n)],
                         "hovernext_class": "epithelial"})


def _call(nuc, x, y):
    img = np.zeros((40, 40), np.float32)
    return warp_centroids(nuc, x, y, moving_shape=img.shape, fixed_img=img,
                          moving_img=img, transformlist=[], work_mpp=1.0)


def test_no_centroid_in_the_moving_frame_is_a_frame_error():
    nuc = _nuclei()
    with pytest.raises(ValueError, match="coordinate frame"):
        _call(nuc, nuc["x"].values + 1000, nuc["y"].values)


def test_nothing_surviving_the_warp_is_a_registration_failure(monkeypatch):
    class _Empty:
        def numpy(self):
            return np.zeros((40, 40), np.float32)

    monkeypatch.setattr(points.ants, "apply_transforms", lambda **kw: _Empty())
    nuc = _nuclei()
    with pytest.raises(RuntimeError, match="registration has failed"):
        _call(nuc, nuc["x"].values, nuc["y"].values)


def test_raw_coordinates_default_to_the_tables_own(monkeypatch):
    monkeypatch.setattr(points.ants, "apply_transforms",
                        lambda fixed, moving, transformlist, interpolator: moving)
    nuc = _nuclei()
    w = _call(nuc, nuc["x"].values, nuc["y"].values)
    assert w.n_recovered == 5
    assert np.allclose(np.sort(w.df["he_x_raw"].values), nuc["x"].values)

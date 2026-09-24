"""Coordinates round to the nearest pixel; truncation biased everything down-left."""
import numpy as np
import pandas as pd
import pytest

from sharp import read_labvals
from sharp.labels import LookupDecoder
from sharp.matching_qc import induced_offset_response, match_metrics_in_footprint


def _striped_labels(h=20, w=20):
    """Columns 6-9 hold cell 1: a centroid at x=5.7 belongs to it, x=5.2 does not."""
    labels = np.zeros((h, w), np.int64)
    labels[:, 6:10] = 1
    return labels


def test_the_label_under_a_centroid_is_the_nearest_pixel():
    labels = _striped_labels()
    df = pd.DataFrame({"warped_x_workpx": [5.7, 5.2, 9.4, 9.6],
                       "warped_y_workpx": [10.0] * 4})
    got = read_labvals(df, labels)["labVal"].tolist()
    #        5.7 -> px 6 (cell)   5.2 -> px 5 (background)
    #        9.4 -> px 9 (cell)   9.6 -> px 10 (background)
    assert got == [1, 0, 1, 0]


def test_rounding_out_of_bounds_stays_out_of_bounds():
    labels = _striped_labels(h=20, w=20)
    df = pd.DataFrame({"warped_x_workpx": [19.6, -0.6, 0.4],
                       "warped_y_workpx": [10.0, 10.0, 10.0]})
    assert read_labvals(df, labels)["labVal"].tolist() == [0, 0, 0]


def test_the_offset_scorer_uses_the_same_lookup():
    """At zero offset the control must reproduce the headline rate exactly; a
    second copy of the truncating lookup would make them disagree."""
    labels = _striped_labels(h=20, w=40)
    labels[:, 26:30] = 2
    warped = pd.DataFrame({
        "hovernext_id": ["a", "b"], "hovernext_class": ["epithelial"] * 2,
        "warped_x_workpx": [5.7, 25.7], "warped_y_workpx": [10.0, 10.0],
    })
    footprint = np.ones(labels.shape, bool)
    decoder = LookupDecoder({1: "cell_1", 2: "cell_2"})
    from sharp.points import build_final_dataframe, decode_cell_ids

    final = build_final_dataframe(decode_cell_ids(read_labvals(warped, labels), decoder))
    headline = match_metrics_in_footprint(final, footprint, n_cells=2)
    control = induced_offset_response(warped, labels, decoder, footprint,
                                      work_mpp=1.0, offsets_um=(0.0,), n_cells=2)
    assert headline.pct_1to1 == 100.0                      # both centroids round into a cell
    assert control["pct_1to1"].iloc[0] == headline.pct_1to1
    assert control["pct_matched"].iloc[0] == headline.pct_matched


def test_warped_centroids_are_stamped_at_the_rounded_pixel(monkeypatch):
    pytest.importorskip("ants")
    import sharp.points as points
    from sharp import warp_centroids

    monkeypatch.setattr(points.ants, "apply_transforms",
                        lambda fixed, moving, transformlist, interpolator: moving)
    img = np.zeros((40, 40), np.float32)
    nuc = pd.DataFrame({"x": [10.6], "y": [20.4], "hovernext_id": ["n0"],
                        "hovernext_class": ["epithelial"]})
    w = warp_centroids(nuc, np.array([10.6]), np.array([20.4]), moving_shape=img.shape,
                       fixed_img=img, moving_img=img, transformlist=[], work_mpp=1.0)
    # the disk is centred on the rounded pixel (11, 20), not the truncated (10, 20)
    assert w.df["warped_x_workpx"].iloc[0] == pytest.approx(11.0, abs=0.01)
    assert w.df["warped_y_workpx"].iloc[0] == pytest.approx(20.0, abs=0.01)

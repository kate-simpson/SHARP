"""Tests for footprint-restricted matching metrics.

Core property: nuclei outside the capture footprint must be excluded from the
denominator, so the fair rate is >= the all-nuclei rate whenever any nuclei fall
outside the captured region.
"""
import numpy as np
import pandas as pd
import pytest

from sharp.matching_qc import (
    match_metrics_in_footprint, nuclei_in_footprint, FootprintMatchMetrics,
)


def _footprint(H=100, W=100, box=(20, 80, 20, 80)):
    fp = np.zeros((H, W), dtype=bool)
    r0, r1, c0, c1 = box
    fp[r0:r1, c0:c1] = True
    return fp


def _final(coords_and_ids):
    """coords_and_ids: list of (x, y, cell_ID)."""
    xs, ys, ids = zip(*coords_and_ids)
    return pd.DataFrame({
        "warped_x_workpx": xs, "warped_y_workpx": ys, "cell_ID": ids,
    })


def test_nuclei_in_footprint_membership():
    fp = _footprint()
    final = _final([(50, 50, "a"),    # inside
                    (5, 5, "b"),      # outside (top-left)
                    (90, 90, "c")])   # outside (bottom-right)
    mask = nuclei_in_footprint(final, fp)
    assert list(mask) == [True, False, False]


def test_out_of_bounds_coords_count_as_outside():
    fp = _footprint()
    final = _final([(50, 50, "a"), (99999, 50, "b"), (-3, 50, "c")])
    mask = nuclei_in_footprint(final, fp)
    assert list(mask) == [True, False, False]


def test_restricted_denominator_raises_the_rate():
    """Half the nuclei outside the footprint -> fair rate ~2x the all-nuclei rate."""
    fp = _footprint()
    # 40 matched nuclei inside, 40 unmatched nuclei outside
    inside = [(50, 50, f"c{i}") for i in range(40)]
    outside = [(5, 5, None) for _ in range(40)]
    m = match_metrics_in_footprint(_final(inside + outside), fp)

    assert m.n_nuclei_total == 80
    assert m.n_nuclei_in_footprint == 40
    assert m.pct_matched == 100.0          # all in-footprint nuclei matched
    assert m.pct_matched_all == 50.0       # but only half of ALL nuclei
    assert m.pct_matched > m.pct_matched_all


def test_1to1_counted_within_footprint():
    fp = _footprint()
    # inside: c1 gets one nucleus (1:1), c2 gets three (not 1:1)
    inside = [(50, 50, "c1"), (51, 51, "c2"), (52, 52, "c2"), (53, 53, "c2")]
    outside = [(5, 5, "c9")]               # matched but outside footprint
    m = match_metrics_in_footprint(_final(inside + outside), fp)
    assert m.n_nuclei_in_footprint == 4
    assert m.n_cells_hit == 2
    assert m.n_1to1 == 1
    assert m.pct_1to1 == 25.0              # 1 of 4 in-footprint nuclei


def test_all_inside_footprint_matches_plain_metric():
    fp = _footprint(box=(0, 100, 0, 100))  # footprint = whole frame
    final = _final([(50, 50, "a"), (10, 10, "b"), (20, 20, None)])
    m = match_metrics_in_footprint(final, fp)
    assert m.frac_nuclei_in_footprint == 1.0
    assert m.pct_matched == m.pct_matched_all   # denominators identical


def test_missing_coord_columns_raises():
    fp = _footprint()
    bad = pd.DataFrame({"cell_ID": ["a", "b"]})
    with pytest.raises(ValueError, match="warped"):
        nuclei_in_footprint(bad, fp)


def test_metrics_serializable():
    fp = _footprint()
    m = match_metrics_in_footprint(_final([(50, 50, "a")]), fp)
    import json
    json.dumps(m.to_dict())

"""Matching quality: label census, cell-side ceiling, offset control, distance."""
import numpy as np
import pandas as pd
import pytest

from sharp.labels import LookupDecoder
from sharp.matching_qc import (
    centroid_distance,
    induced_offset_response,
    label_stats,
    match_metrics_in_footprint,
)


# ---- label census --------------------------------------------------------- #
def test_label_stats_matches_a_direct_computation():
    rng = np.random.default_rng(0)
    labels = np.zeros((97, 83), dtype=np.int64)
    # large values, as CosMx's Szudzik encoding produces
    for v in rng.choice(np.arange(1, 10**7), size=40, replace=False):
        r, c = rng.integers(0, 90), rng.integers(0, 76)
        labels[r:r + rng.integers(2, 8), c:c + rng.integers(2, 8)] = v
    st = label_stats(labels, block_rows=7)          # blocks split most labels
    ref = np.unique(labels[labels > 0])
    assert np.array_equal(st.ids, ref) and st.n == ref.size
    for i, v in enumerate(st.ids):
        rr, cc = np.nonzero(labels == v)
        assert st.area_px[i] == rr.size
        assert st.cy[i] == pytest.approx(rr.mean())
        assert st.cx[i] == pytest.approx(cc.mean())


def test_label_stats_empty_lookup_and_diameter():
    empty = label_stats(np.zeros((5, 5), dtype=np.uint32))
    assert empty.n == 0 and empty.mean_equivalent_diameter_um(1.0) is None
    labels = np.zeros((10, 10), dtype=np.uint32)
    labels[0:4, 0:4] = 7                                        # 16 px
    st = label_stats(labels)
    assert list(st.index_of([7, 3])) == [0, -1]
    assert st.mean_equivalent_diameter_um(0.5) == pytest.approx(2 * np.sqrt(16 / np.pi) * 0.5)


# ---- nucleus side and cell side --------------------------------------------- #
def _final(rows):
    xs, ys, ids = zip(*rows)
    return pd.DataFrame({"warped_x_workpx": xs, "warped_y_workpx": ys, "cell_ID": ids})


def test_cell_side_rate_against_its_ceiling():
    fp = np.zeros((100, 100), dtype=bool)
    fp[10:90, 10:90] = True
    final = _final([(20, 20, "A"), (21, 20, "A"), (40, 40, "B"), (60, 60, "C"),
                    (5, 5, "D")])                 # outside the footprint
    m = match_metrics_in_footprint(final, fp, n_cells=10)
    assert m.n_nuclei_in_footprint == 4
    assert m.pct_1to1 == 50.0                     # B and C, of 4 nuclei
    assert m.pct_cells_hit == 30.0                # A, B, C of 10 cells
    assert m.pct_cells_1to1 == 20.0               # B and C
    assert m.pct_cells_ceiling == 40.0            # 4 nuclei for 10 cells
    assert m.pct_of_ceiling == 50.0


def test_cell_side_left_unset_without_a_cell_count():
    m = match_metrics_in_footprint(_final([(5, 5, "A")]), np.ones((10, 10), bool))
    assert m.n_cells is None and m.pct_cells_1to1 is None and m.pct_of_ceiling is None


def test_ceiling_caps_at_100_when_nuclei_outnumber_cells():
    fp = np.ones((10, 10), bool)
    m = match_metrics_in_footprint(_final([(1, 1, "A"), (2, 2, "A"), (3, 3, "B")]), fp, n_cells=2)
    assert m.pct_cells_ceiling == 100.0 and m.pct_cells_1to1 == 50.0 and m.pct_of_ceiling == 50.0


# ---- induced-offset control ------------------------------------------------- #
def _row_of_cells(n=10, cell=8, period=16):
    """8-px square cells every 16 px, a nucleus at each centre (4 px in)."""
    labels = np.zeros((40, n * period + 20), dtype=np.int64)
    lut, rows = {}, []
    for i in range(n):
        c0 = 4 + i * period
        labels[10:18, c0:c0 + cell] = i + 1
        lut[i + 1] = f"cell_{i}"
        rows.append({"hovernext_id": f"n{i}", "hovernext_class": "epithelial",
                     "warped_x_workpx": float(c0 + cell // 2), "warped_y_workpx": 14.0})
    return labels, LookupDecoder(lut), pd.DataFrame(rows)


def test_offset_response_falls_once_nuclei_leave_their_cells():
    labels, dec, warped = _row_of_cells()
    fp = np.ones(labels.shape, bool)
    r = induced_offset_response(warped, labels, dec, fp, work_mpp=1.0, n_cells=10)
    assert dict(zip(r["offset_um"], r["pct_1to1"])) == {0.0: 100.0, 2.0: 100.0, 5.0: 0.0, 10.0: 0.0}
    assert r["pct_cells_1to1"].tolist() == [100.0, 100.0, 0.0, 0.0]


def test_offset_is_converted_from_microns_at_work_mpp():
    labels, dec, warped = _row_of_cells()
    fp = np.ones(labels.shape, bool)
    # at 0.5 um/px, 2 um is 4 px: from the centre to just past the cell edge
    r = induced_offset_response(warped, labels, dec, fp, work_mpp=0.5, offsets_um=(2.0,))
    assert r["pct_1to1"].tolist() == [0.0]


# ---- centroid distance -------------------------------------------------------- #
def _distance_case():
    labels = np.zeros((60, 60), dtype=np.int64)
    labels[5:14, 5:14] = 1            # 9 x 9: centroid at the middle pixel (9, 9)
    labels[5:14, 25:34] = 2           # centroid (9, 29)
    labels[30:39, 5:14] = 3
    labels[30:39, 45:54] = 4          # outside the footprint below
    fp = np.ones(labels.shape, dtype=bool)
    fp[:, 44:] = False
    final = pd.DataFrame({
        "warped_x_workpx": [13.0, 29.0, 9.0, 10.0, 49.0, 20.0],
        "warped_y_workpx": [12.0, 9.0, 34.0, 35.0, 34.0, 50.0],
        "labVal":          [1, 2, 3, 3, 4, 0],
    })
    return labels, fp, final


def test_distance_uses_only_one_to_one_nuclei_in_the_footprint():
    labels, fp, final = _distance_case()
    d = centroid_distance(final, fp, labels, work_mpp=0.5,
                          mean_cell_diameter_um=6.0, reference="nucleus")
    # cell 1: (3, 4) px off = 5 px = 2.5 um; cell 2: exact; cell 3 has two
    # nuclei; cell 4 is outside the footprint; labVal 0 matched nothing
    assert d.n_pairs == 2
    assert sorted(np.round(d.distances_um, 6)) == [0.0, 2.5]
    assert d.median_um == 1.25
    assert d.threshold_um == 3.0 and d.frac_within_threshold == 1.0
    assert d.reference == "nucleus" and "distances_um" not in d.to_dict()


def test_distance_threshold_is_half_the_cell_diameter():
    labels, fp, final = _distance_case()
    d = centroid_distance(final, fp, labels, work_mpp=0.5, mean_cell_diameter_um=4.0)
    assert d.threshold_um == 2.0 and d.frac_within_threshold == 0.5
    assert d.reference == "cell"


def test_distance_accepts_a_precomputed_census_and_needs_one():
    labels, fp, final = _distance_case()
    d = centroid_distance(final, fp, stats=label_stats(labels), work_mpp=0.5)
    assert d.n_pairs == 2 and d.threshold_um is None
    with pytest.raises(ValueError):
        centroid_distance(final, fp)

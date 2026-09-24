"""Tests for the parts that don't require ANTs, zarr, or real data."""

import numpy as np
import pandas as pd

from sharp.pairing import build_cell_ids, pair_szudzik, unpair_szudzik
from sharp.io_images import pad_to, percentile_normalize
from sharp.points import read_labvals, decode_cell_ids


def test_szudzik_roundtrip():
    fov = np.array([0, 1, 5, 10, 117, 3])
    cell = np.array([0, 2, 5, 1, 40, 9])
    z = pair_szudzik(fov, cell)
    f2, c2 = unpair_szudzik(z)
    assert np.array_equal(f2, fov)
    assert np.array_equal(c2, cell)


def test_szudzik_background_zero():
    f, c = unpair_szudzik(np.array([0]))
    assert f[0] == 0 and c[0] == 0


def test_build_cell_ids():
    z = pair_szudzik(np.array([7]), np.array([3]))
    fovs, cells, ids = build_cell_ids(z, slide_id=1)
    assert fovs[0] == 7 and cells[0] == 3
    assert ids[0] == "c_1_7_3"
    # zero label -> None id
    _, _, ids0 = build_cell_ids(np.array([0]), slide_id=1)
    assert ids0[0] is None


def test_pad_to_pads_and_crops():
    img = np.ones((3, 4), dtype=np.float32)
    padded = pad_to(img, 5, 5)
    assert padded.shape == (5, 5)
    assert padded[:3, :4].sum() == 12
    cropped = pad_to(img, 2, 2)
    assert cropped.shape == (2, 2)


def test_percentile_normalize_range():
    img = np.arange(100, dtype=np.float32).reshape(10, 10)
    out = percentile_normalize(img)
    assert out.min() >= 0 and out.max() <= 1


def test_read_and_decode():
    labels = np.zeros((10, 10), dtype=np.uint32)
    z = int(pair_szudzik(np.array([4]), np.array([2]))[0])
    labels[5, 6] = z
    df = pd.DataFrame(
        {"warped_x_workpx": [6, 0], "warped_y_workpx": [5, 0],
         "hovernext_id": ["hn_0", "hn_1"], "hovernext_class": ["a", "b"]}
    )
    df = read_labvals(df, labels)
    assert df.loc[0, "labVal"] == z
    assert df.loc[1, "labVal"] == 0
    df = decode_cell_ids(df, slide_id=1)
    assert df.loc[0, "cell_ID"] == "c_1_4_2"
    assert df.loc[1, "cell_ID"] is None


# --------------------------------------------------------------------------- #
# SyN resource estimation
# --------------------------------------------------------------------------- #
def test_memory_estimate_separates_real_failures_from_the_success():
    """Calibrated against a real cohort batch: 2 OOM kills, 1 completion.

    COL (828 MP) and PANC (984 MP) were killed by the OS after 86 and 48
    minutes; PDAC (284 MP) finished. Any estimator worth having must put the
    first two above a sane budget and the third below it.
    """
    from sharp.registration import estimate_syn_memory_gb, recommend_work_mpp

    failed = {"COL": (35551, 23287), "PANC": (42909, 22922)}
    ok = {"PDAC": (22035, 12903)}

    for name, shape in failed.items():
        assert estimate_syn_memory_gb(shape) > 24, name
        assert recommend_work_mpp(shape, 1.0) > 1.0, f"{name} should be coarsened"
    for name, shape in ok.items():
        assert estimate_syn_memory_gb(shape) < 16, name
        assert recommend_work_mpp(shape, 1.0) == 1.0, f"{name} ran fine as-is"


def test_recommendation_brings_canvas_within_budget():
    """The suggested work_mpp must actually solve the problem."""
    from sharp.registration import estimate_syn_memory_gb, recommend_work_mpp

    for shape in [(35551, 23287), (42909, 22922), (60000, 40000)]:
        rec = recommend_work_mpp(shape, 1.0, budget_gb=12.0)
        scaled = (int(shape[0] / rec), int(shape[1] / rec))
        assert estimate_syn_memory_gb(scaled) <= 12.0, (shape, rec)


def test_memory_scales_with_the_square_of_resolution():
    from sharp.registration import estimate_syn_memory_gb

    fine = estimate_syn_memory_gb((40000, 20000))
    coarse = estimate_syn_memory_gb((20000, 10000))
    assert abs(fine / coarse - 4.0) < 0.01


def test_syn_failure_message_is_actionable(monkeypatch):
    """'error code 1' on its own tells the user nothing after an hour."""
    import numpy as np
    import pytest as _pytest
    import sharp.registration as R

    ants = _pytest.importorskip("ants")
    calls = {"n": 0}

    def fake_registration(*a, **k):
        calls["n"] += 1
        if k.get("type_of_transform") == "SyNOnly":
            raise RuntimeError("Registration failed with error code 1")
        arr = np.zeros((64, 64), np.float32)
        return {"fwdtransforms": ["t.mat"], "invtransforms": ["t.mat"],
                "warpedmovout": ants.from_numpy(arr)}

    monkeypatch.setattr(R.ants, "registration", fake_registration)
    fixed = np.zeros((64, 64), np.float32)
    moving = np.zeros((64, 64), np.float32)

    with _pytest.raises(RuntimeError) as e:
        R.register(fixed, moving, 1.0, verbose=False)
    msg = str(e.value)
    assert "memory" in msg.lower()
    assert "work_mpp" in msg          # the cheapest fix
    assert "he_crop" in msg           # and the better one

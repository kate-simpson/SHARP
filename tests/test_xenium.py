"""Tests for the Xenium loader, rasterizer, and the platform abstraction.

Everything here runs on synthetic data -- no Xenium export, no ANTs, no GPU.
"""

import json

import numpy as np
import pandas as pd
import pytest

from sharp.config import RegistrationConfig
from sharp.labels import LookupDecoder, SzudzikDecoder, decoder_for
from sharp.pairing import pair_szudzik
from sharp.points import decode_cell_ids, meta_columns_for
from sharp.xenium import (
    XENIUM_MPP_FALLBACK,
    rasterize_boundaries,
    read_boundaries,
    resolve_boundaries_path,
    resolve_pixel_size,
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _square(cell_id, x0, y0, side):
    """Axis-aligned square polygon in microns, as a boundaries-table fragment."""
    return pd.DataFrame(
        {
            "cell_id": [cell_id] * 4,
            "vertex_x": [x0, x0 + side, x0 + side, x0],
            "vertex_y": [y0, y0, y0 + side, y0 + side],
        }
    )


# --------------------------------------------------------------------------- #
# rasterization
# --------------------------------------------------------------------------- #
def test_rasterize_assigns_sequential_codes_and_maps_back():
    bounds = pd.concat([_square("aaa-1", 0, 0, 10), _square("bbb-1", 20, 20, 10)])
    labels, lut = rasterize_boundaries(bounds, work_mpp=1.0, shape=(40, 40))

    assert labels.dtype == np.uint32
    assert set(lut.keys()) == {1, 2}
    assert set(lut.values()) == {"aaa-1", "bbb-1"}
    # every nonzero raster value has an entry in the map
    for v in np.unique(labels[labels > 0]):
        assert int(v) in lut


def test_rasterize_places_polygons_at_micron_coordinates():
    bounds = _square("aaa-1", 10, 20, 10)
    labels, lut = rasterize_boundaries(bounds, work_mpp=1.0, shape=(50, 50))
    code = [k for k, v in lut.items() if v == "aaa-1"][0]
    ys, xs = np.where(labels == code)
    # microns -> pixels is a straight divide by work_mpp; no flip, no offset
    assert xs.min() == 10 and ys.min() == 20
    assert xs.max() <= 20 and ys.max() <= 30


def test_rasterize_respects_work_mpp_scaling():
    bounds = _square("aaa-1", 0, 0, 20)
    fine, _ = rasterize_boundaries(bounds, work_mpp=0.5, shape=(100, 100))
    coarse, _ = rasterize_boundaries(bounds, work_mpp=2.0, shape=(100, 100))
    # a 20um square covers 4x as many pixels at 0.5um/px as at 2.0um/px per axis
    assert (fine > 0).sum() > (coarse > 0).sum() * 8


def test_rasterize_shape_matches_requested_canvas():
    bounds = _square("aaa-1", 0, 0, 5)
    labels, _ = rasterize_boundaries(bounds, work_mpp=1.0, shape=(17, 23))
    assert labels.shape == (17, 23)


def test_rasterize_empty_raises():
    empty = pd.DataFrame({"cell_id": [], "vertex_x": [], "vertex_y": []})
    with pytest.raises(ValueError):
        rasterize_boundaries(empty, work_mpp=1.0, shape=(10, 10))


def test_rasterize_handles_unsorted_interleaved_polygons():
    """Vertices for different cells may be interleaved; grouping must be exact."""
    a, b = _square("aaa-1", 0, 0, 10), _square("bbb-1", 20, 20, 10)
    interleaved = pd.concat([a.iloc[:2], b.iloc[:2], a.iloc[2:], b.iloc[2:]])
    labels, lut = rasterize_boundaries(interleaved, work_mpp=1.0, shape=(40, 40))
    assert len(lut) == 2
    # each cell still occupies its own corner
    codes = {v: k for k, v in lut.items()}
    ys_a, xs_a = np.where(labels == codes["aaa-1"])
    ys_b, xs_b = np.where(labels == codes["bbb-1"])
    assert xs_a.max() < xs_b.min()


# --------------------------------------------------------------------------- #
# boundaries IO
# --------------------------------------------------------------------------- #
def test_read_boundaries_normalizes_column_names(tmp_path):
    p = tmp_path / "nucleus_boundaries.csv"
    _square("aaa-1", 0, 0, 5).rename(
        columns={"vertex_x": "x", "vertex_y": "y"}
    ).to_csv(p, index=False)
    df = read_boundaries(p)
    assert list(df.columns) == ["cell_id", "vertex_x", "vertex_y"]


def test_read_boundaries_missing_column_raises(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"cell_id": ["a"], "vertex_x": [1.0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="vertex_y"):
        read_boundaries(p)


def test_resolve_boundaries_prefers_nucleus(tmp_path):
    (tmp_path / "nucleus_boundaries.csv.gz").write_bytes(b"")
    (tmp_path / "cell_boundaries.csv.gz").write_bytes(b"")
    assert resolve_boundaries_path(tmp_path, "nucleus").name == "nucleus_boundaries.csv.gz"
    assert resolve_boundaries_path(tmp_path, "cell").name == "cell_boundaries.csv.gz"


def test_resolve_boundaries_rejects_bad_kind(tmp_path):
    with pytest.raises(ValueError):
        resolve_boundaries_path(tmp_path, "membrane")


# --------------------------------------------------------------------------- #
# pixel size resolution
# --------------------------------------------------------------------------- #
def test_pixel_size_override_wins(tmp_path):
    (tmp_path / "experiment.xenium").write_text(json.dumps({"pixel_size": 0.2138}))
    assert resolve_pixel_size(tmp_path, override=0.5) == 0.5


def test_pixel_size_from_experiment_json(tmp_path):
    (tmp_path / "experiment.xenium").write_text(json.dumps({"pixel_size": 0.2138}))
    assert resolve_pixel_size(tmp_path) == pytest.approx(0.2138)


def test_pixel_size_falls_back_when_nothing_declared(tmp_path):
    assert resolve_pixel_size(tmp_path) == pytest.approx(XENIUM_MPP_FALLBACK)


# --------------------------------------------------------------------------- #
# decoders
# --------------------------------------------------------------------------- #
def test_lookup_decoder_roundtrip():
    dec = LookupDecoder(int_to_cell_id={1: "aaa-1", 2: "bbb-1"})
    out = dec.decode(np.array([1, 2, 0]))
    assert list(out["cell_ID"]) == ["aaa-1", "bbb-1", None]
    assert out["fov"].isna().all()
    assert dec.has_fov is False


def test_lookup_decoder_unknown_label_is_null():
    dec = LookupDecoder(int_to_cell_id={1: "aaa-1"})
    assert dec.decode(np.array([99]))["cell_ID"].iloc[0] is None


def test_szudzik_decoder_matches_legacy_output():
    dec = SzudzikDecoder(slide_id=1)
    z = pair_szudzik(np.array([4]), np.array([2]))
    out = dec.decode(z)
    assert out["cell_ID"].iloc[0] == "c_1_4_2"
    assert out["fov"].iloc[0] == 4
    assert dec.has_fov is True


def test_decode_cell_ids_accepts_decoder_and_legacy_slide_id():
    labels = np.zeros((10, 10), dtype=np.uint32)
    df = pd.DataFrame({"labVal": [int(pair_szudzik(np.array([4]), np.array([2]))[0]), 0]})

    via_decoder = decode_cell_ids(df, SzudzikDecoder(slide_id=1))
    via_legacy = decode_cell_ids(df, slide_id=1)
    assert list(via_decoder["cell_ID"]) == list(via_legacy["cell_ID"]) == ["c_1_4_2", None]
    # legacy alias column preserved for existing CosMx scripts
    assert "cosmx_cell_local" in via_decoder.columns


def test_decode_cell_ids_xenium_has_no_cosmx_alias():
    df = pd.DataFrame({"labVal": [1, 0]})
    out = decode_cell_ids(df, LookupDecoder(int_to_cell_id={1: "aaa-1"}))
    assert "cosmx_cell_local" not in out.columns
    assert list(out["cell_ID"]) == ["aaa-1", None]


def test_decoder_for_dispatches_on_platform():
    cfg_c = RegistrationConfig(platform="cosmx", slide_id=3)
    assert isinstance(decoder_for(cfg_c), SzudzikDecoder)

    cfg_x = RegistrationConfig(platform="xenium")
    assert isinstance(decoder_for(cfg_x, {1: "a"}), LookupDecoder)
    with pytest.raises(ValueError, match="rasterize_boundaries"):
        decoder_for(cfg_x)


# --------------------------------------------------------------------------- #
# config validation
# --------------------------------------------------------------------------- #
def test_config_rejects_unknown_platform():
    with pytest.raises(ValueError, match="platform"):
        RegistrationConfig(platform="merscope")


def test_config_rejects_bad_boundaries_kind():
    with pytest.raises(ValueError, match="xenium_boundaries"):
        RegistrationConfig(platform="xenium", xenium_boundaries="membrane")


def test_config_rejects_cosmx_only_options_on_xenium(tmp_path):
    with pytest.raises(ValueError, match="CosMx-only"):
        RegistrationConfig(platform="xenium", xenium_dir=tmp_path, drop_fovs=[1, 2])
    with pytest.raises(ValueError, match="CosMx-only"):
        RegistrationConfig(platform="xenium", xenium_dir=tmp_path, sample_token="A")


def test_config_coerces_xenium_paths_to_path(tmp_path):
    cfg = RegistrationConfig(platform="xenium", xenium_dir=str(tmp_path))
    assert cfg.xenium_dir == tmp_path


def test_config_defaults_stay_cosmx():
    cfg = RegistrationConfig()
    assert cfg.platform == "cosmx"
    assert cfg.xenium_boundaries == "nucleus"


def test_meta_columns_differ_by_platform():
    assert "cell_area" in meta_columns_for("xenium")
    assert "Area.um2" in meta_columns_for("cosmx")


# --------------------------------------------------------------------------- #
# column-alias regression (Xenium Ranger >= 2.0 ships cell_id AND label_id)
# --------------------------------------------------------------------------- #
def test_read_boundaries_with_both_cell_id_and_label_id(tmp_path):
    """`label_id` must not collide with `cell_id` into a duplicate column.

    Regression: mapping both aliases onto `cell_id` produced two columns of that
    name, so `df["cell_id"]` returned a DataFrame and every downstream truth
    test raised "The truth value of a Series is ambiguous".
    """
    p = tmp_path / "nucleus_boundaries.csv"
    df = _square("aaa-1", 0, 0, 5)
    df["label_id"] = 1
    df.to_csv(p, index=False)

    out = read_boundaries(p)
    assert list(out.columns) == ["cell_id", "vertex_x", "vertex_y"]
    assert out.columns.duplicated().sum() == 0
    # the real cell_id wins over label_id
    assert out["cell_id"].nunique() == 1
    assert out["cell_id"].iloc[0] == "aaa-1"
    # and it still rasterizes
    labels, lut = rasterize_boundaries(out, work_mpp=1.0, shape=(20, 20))
    assert list(lut.values()) == ["aaa-1"]
    assert (labels > 0).sum() > 0


def test_read_boundaries_falls_back_to_label_id(tmp_path):
    """When only `label_id` is present it is used as the cell identifier."""
    p = tmp_path / "b.csv"
    df = _square("ignored", 0, 0, 5).drop(columns=["cell_id"])
    df["label_id"] = 7
    df.to_csv(p, index=False)
    out = read_boundaries(p)
    assert out["cell_id"].iloc[0] == 7


# --------------------------------------------------------------------------- #
# point orientation must match the image orientation exactly, all 8 combos
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("rot90_k", [0, 1, 2, 3])
@pytest.mark.parametrize("fliplr", [False, True])
def test_point_orientation_matches_image_orientation(rot90_k, fliplr):
    """Ground truth: put a marker pixel in the image, orient the image, and
    check the point mapping predicts where the marker actually ended up.
    """
    from sharp.io_images import _orient
    from sharp.points import orient_points_to_moving

    H, W = 37, 53
    img = np.zeros((H, W), dtype=np.int32)
    y_raw, x_raw = 11, 29
    img[y_raw, x_raw] = 1

    oriented = _orient(img, rot90_k, fliplr)
    true_row, true_col = [int(v) for v in np.argwhere(oriented == 1)[0]]

    x_moved, y_moved = orient_points_to_moving(
        np.array([x_raw]), np.array([y_raw]),
        oriented.shape + (3,),
        he_pyramid_downsample=4, he_level_used=0,
        he_full_mpp=1.0, work_mpp=1.0,
        rot90_k=rot90_k, fliplr=fliplr,
    )
    assert (int(round(x_moved[0])), int(round(y_moved[0]))) == (true_col, true_row)


@pytest.mark.parametrize("rot90_k", [0, 1, 2, 3])
@pytest.mark.parametrize("fliplr", [False, True])
def test_point_orientation_survives_mpp_and_level_scaling(rot90_k, fliplr):
    """Same check with a downsampled pyramid level and a non-unit work_mpp."""
    from sharp.io_images import _orient
    from sharp.points import orient_points_to_moving

    H, W = 64, 96          # full-resolution
    level, ds, mpp, work = 1, 4, 0.25, 1.0
    img = np.zeros((H // ds, W // ds), dtype=np.int32)
    y_raw, x_raw = 20, 40                       # full-res coords
    img[y_raw // ds, x_raw // ds] = 1
    oriented = _orient(img, rot90_k, fliplr)
    true_row, true_col = [int(v) for v in np.argwhere(oriented == 1)[0]]

    x_moved, y_moved = orient_points_to_moving(
        np.array([x_raw]), np.array([y_raw]),
        oriented.shape + (3,),
        he_pyramid_downsample=ds, he_level_used=level,
        he_full_mpp=mpp, work_mpp=work,
        rot90_k=rot90_k, fliplr=fliplr,
    )
    # full-res px -> um -> work px; marker cell is ds*mpp/work wide
    tol = ds * mpp / work
    assert abs(x_moved[0] - true_col) <= tol
    assert abs(y_moved[0] - true_row) <= tol


def test_point_orientation_rejects_out_of_range_coords():
    from sharp.points import orient_points_to_moving

    with pytest.raises(ValueError, match="exceed the inferred H&E"):
        orient_points_to_moving(
            np.array([9999]), np.array([5]), (50, 50, 3),
            he_pyramid_downsample=4, he_level_used=0,
            he_full_mpp=1.0, work_mpp=1.0, rot90_k=1, fliplr=True,
        )

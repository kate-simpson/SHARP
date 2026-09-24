"""Tests for the orientation picker (logic + headless grid)."""

import numpy as np
import tifffile
import zarr

from sharp import RegistrationConfig
from sharp.orient_picker import (
    ORIENTATIONS, load_orientation_thumbs, orientation_grid,
)
from sharp.io_images import _orient


def test_orientations_are_eight_unique():
    assert len(ORIENTATIONS) == 8
    assert len(set(ORIENTATIONS)) == 8


def test_orient_matches_rot90_fliplr():
    a = np.arange(12).reshape(3, 4)
    assert np.array_equal(_orient(a, 0, False), a)
    assert np.array_equal(_orient(a, 1, False), np.rot90(a, 1))
    assert np.array_equal(_orient(a, 1, True), np.fliplr(np.rot90(a, 1)))
    assert np.array_equal(_orient(a, 2, True), np.fliplr(np.rot90(a, 2)))


def _synthetic_config(tmp_path):
    for name in ("DNA", "labels"):
        d = tmp_path / "images" / name
        g = zarr.open_group(str(d), mode="w")
        img = np.zeros((400, 300), dtype=np.uint16)
        img[50:150, 40:120] = 5000
        try:
            arr = g.create_array("0", shape=(1, 400, 300), chunks=(1, 128, 128), dtype="uint16")
            arr[:] = img[None]
        except AttributeError:  # older zarr
            g.create_dataset("0", data=img[None], chunks=(1, 128, 128))
    he = np.full((300, 400, 3), 230, np.uint8)
    he[30:90, 60:200] = (150, 80, 160)
    he_path = tmp_path / "he.ome.tif"
    tifffile.imwrite(str(he_path), he, photometric="rgb")
    from sharp.config import PixelSizes
    return RegistrationConfig(
        cosmx_zarr_dna=tmp_path / "images" / "DNA",
        cosmx_zarr_labels=tmp_path / "images" / "labels",
        he_pyramid=he_path, out_dir=tmp_path / "out", slide_id="syn",
        pixels=PixelSizes(cosmx_mpp=0.12, he_full_mpp=0.23,
                          he_pyramid_downsample=4),
    )


def test_load_thumbs_and_grid(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    cfg = _synthetic_config(tmp_path)
    thumbs = load_orientation_thumbs(cfg, thumb_mpp=0.5)
    assert thumbs.dna.ndim == 2
    assert thumbs.he_rgb.shape[-1] == 3
    orientation_grid(cfg, thumb_mpp=0.5, save_path=tmp_path / "grid.png", show=False)
    assert (tmp_path / "grid.png").exists()


def test_thumbs_requires_zarr_paths(tmp_path):
    import pytest
    he = np.full((50, 50, 3), 200, np.uint8)
    he_path = tmp_path / "he.tif"
    tifffile.imwrite(str(he_path), he, photometric="rgb")
    from sharp.config import PixelSizes
    cfg = RegistrationConfig(he_pyramid=he_path, out_dir=tmp_path, slide_id="x",
                             pixels=PixelSizes(he_full_mpp=0.25))
    with pytest.raises(ValueError, match="stitched CosMx zarrs"):
        load_orientation_thumbs(cfg)

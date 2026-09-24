"""The pyramid downsample is checked against the file, not assumed."""
import numpy as np
import pytest
import tifffile

from sharp import load_he


def _pyramid(path, h=512, w=512, factor=2, levels=3):
    """A tiled pyramid whose levels really step by `factor`."""
    rng = np.random.default_rng(0)
    base = (rng.random((h, w, 3)) * 60 + 150).astype(np.uint8)
    base[128:384, 128:384] = (150, 90, 170)
    with tifffile.TiffWriter(path) as tw:
        tw.write(base, subifds=levels - 1, tile=(64, 64))
        for i in range(1, levels):
            step = factor ** i
            tw.write(base[::step, ::step], subfiletype=1, tile=(64, 64))
    return path


def test_a_wrong_downsample_is_refused_with_the_measured_factor(tmp_path):
    path = _pyramid(tmp_path / "slide.tif", factor=2)
    # he_full_mpp * 4**1 == 1.0 picks level 1, which is really 2x, not 4x
    with pytest.raises(ValueError, match="he_pyramid_downsample=2"):
        load_he(path, he_full_mpp=0.25, he_pyramid_downsample=4, work_mpp=1.0,
                rot90_k=0, fliplr=False)


def test_the_matching_downsample_loads(tmp_path):
    path = _pyramid(tmp_path / "slide.tif", factor=2)
    he = load_he(path, he_full_mpp=0.25, he_pyramid_downsample=2, work_mpp=1.0,
                 rot90_k=0, fliplr=False)
    assert he.level_used == 2 and he.hematoxylin.shape == (128, 128)


def test_a_factor_four_pyramid_loads_with_four(tmp_path):
    path = _pyramid(tmp_path / "slide.tif", factor=4, levels=2)
    he = load_he(path, he_full_mpp=0.25, he_pyramid_downsample=4, work_mpp=1.0,
                 rot90_k=0, fliplr=False)
    assert he.level_used == 1 and he.hematoxylin.shape == (128, 128)


def test_single_level_exports_are_unaffected(tmp_path):
    path = tmp_path / "flat.tif"
    tifffile.imwrite(path, np.full((256, 256, 3), 200, np.uint8), tile=(64, 64))
    he = load_he(path, he_full_mpp=1.0, he_pyramid_downsample=4, work_mpp=1.0,
                 rot90_k=0, fliplr=False)
    assert he.level_used == 0

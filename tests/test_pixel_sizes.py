"""he_full_mpp is required: no default, and failures happen early."""
import pytest

from sharp import PixelSizes, RegistrationConfig


def test_pixel_sizes_have_no_he_default():
    assert PixelSizes().he_full_mpp is None


def test_config_naming_an_he_without_its_pixel_size_fails(tmp_path):
    with pytest.raises(ValueError, match="he_full_mpp is required"):
        RegistrationConfig(he_pyramid=tmp_path / "he.ome.tif")


def test_config_with_explicit_pixel_size(tmp_path):
    cfg = RegistrationConfig(he_pyramid=tmp_path / "he.ome.tif",
                             pixels=PixelSizes(he_full_mpp=0.25))
    assert cfg.he_full_mpp == 0.25


def test_reading_an_unset_pixel_size_fails():
    cfg = RegistrationConfig()      # no H&E named yet, so construction is allowed
    with pytest.raises(ValueError, match="no default"):
        cfg.he_full_mpp


@pytest.mark.parametrize("bad", [0, -0.25, float("nan")])
def test_nonpositive_pixel_size_is_rejected(bad):
    with pytest.raises(ValueError, match="positive"):
        PixelSizes(he_full_mpp=bad)


def test_run_pipeline_fails_before_loading_anything(tmp_path):
    from sharp import run_pipeline
    cfg = RegistrationConfig(out_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="he_full_mpp"):
        run_pipeline(cfg)
    assert not (tmp_path / "out").exists()       # nothing written

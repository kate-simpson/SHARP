"""JPEG-compressed slides (.ndpi, .svs) need imagecodecs, so it is a dependency."""
import numpy as np
import tifffile

from sharp import load_he, read_he_pixel_size_detail


def _jpeg_tiff(path, h=256, w=320, mpp=0.25):
    """An RGB TIFF with JPEG-compressed tiles: how .ndpi and .svs store pixels."""
    rgb = np.zeros((h, w, 3), np.uint8)
    rgb[..., :] = 230
    rgb[64:192, 80:240] = (150, 90, 170)              # a "tissue" block
    tifffile.imwrite(path, rgb, compression="jpeg", tile=(64, 64),
                     resolution=(1e4 / mpp, 1e4 / mpp), resolutionunit="CENTIMETER")
    return path


def test_a_jpeg_compressed_slide_reads_through_the_he_loader(tmp_path):
    path = _jpeg_tiff(tmp_path / "slide.tif")
    # decoding happens here: without imagecodecs tifffile raises on read
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].compression.name.lower().startswith("jpeg")
        assert tif.pages[0].asarray().shape == (256, 320, 3)

    he = load_he(path, he_full_mpp=0.25, he_pyramid_downsample=4, work_mpp=1.0,
                 rot90_k=0, fliplr=False)
    assert he.hematoxylin.ndim == 2 and he.hematoxylin.size > 0
    assert he.hematoxylin.max() > 0                    # tissue survived deconvolution


def test_the_pixel_size_is_read_from_a_jpeg_tiff(tmp_path):
    path = _jpeg_tiff(tmp_path / "slide.tif", mpp=0.25)
    mpp, source = read_he_pixel_size_detail(path)
    assert mpp == __import__("pytest").approx(0.25, rel=1e-3)
    assert source

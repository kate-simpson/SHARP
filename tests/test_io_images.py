
import pytest

# --------------------------------------------------------------------------- #
# pixel size: vendor headers
# --------------------------------------------------------------------------- #
APERIO_DESC = (
    "Aperio Image Library v11.2.1\r\n"
    "46000x32914 [0,100 46000x32914] (256x256) JPEG/RGB Q=30"
    "|AppMag = 40|StripeWidth = 2040|ScanScope ID = CPAPERIOCS"
    "|Filename = slide|MPP = 0.2425|Left = 25.7|Top = 23.4"
)


def test_reads_mpp_from_aperio_svs_header(tmp_path):
    """Aperio keeps MPP in ImageDescription, not OME-XML or resolution tags.

    Checking only the two standard locations made well-formed .svs files report
    "declares nothing" while OpenSlide-based tools read them fine.
    """
    import numpy as np
    import tifffile
    from sharp.io_images import read_he_pixel_size, read_he_pixel_size_detail

    p = tmp_path / "slide.svs"
    tifffile.imwrite(p, np.zeros((32, 32, 3), np.uint8), description=APERIO_DESC)
    assert read_he_pixel_size(p) == 0.2425
    assert read_he_pixel_size_detail(p) == (0.2425, "aperio-description")


def test_ome_xml_still_wins_over_vendor_header(tmp_path):
    import numpy as np
    import tifffile
    from sharp.io_images import read_he_pixel_size_detail

    p = tmp_path / "both.ome.tif"
    tifffile.imwrite(p, np.zeros((32, 32), np.uint8),
                     metadata={"PhysicalSizeX": 0.34, "PhysicalSizeXUnit": "\u00b5m"})
    val, src = read_he_pixel_size_detail(p)
    assert (round(val, 5), src) == (0.34, "ome-xml")


def test_tiff_resolution_tags_still_read(tmp_path):
    import numpy as np
    import tifffile
    from sharp.io_images import read_he_pixel_size_detail

    p = tmp_path / "res.tif"
    tifffile.imwrite(p, np.zeros((32, 32), np.uint8),
                     resolution=(1e4 / 0.5, 1e4 / 0.5), resolutionunit="CENTIMETER")
    val, src = read_he_pixel_size_detail(p)
    assert (round(val, 5), src) == (0.5, "tiff-resolution")


def test_undeclared_file_reports_none(tmp_path):
    import numpy as np
    import tifffile
    from sharp.io_images import read_he_pixel_size_detail

    p = tmp_path / "bare.tif"
    tifffile.imwrite(p, np.zeros((32, 32), np.uint8))
    assert read_he_pixel_size_detail(p) == (None, None)


@pytest.mark.parametrize("desc,expected", [
    ("|MPP = 0.4990|", 0.499),
    ("|MPP=0.2425|", 0.2425),
    ("|mpp = 0.25|", 0.25),          # case-insensitive
    ("|AppMag = 20|StripeWidth = 2040|", None),   # magnification is not mpp
    ("|MPP = 0.0|", None),           # implausible values rejected
    ("|MPP = 250|", None),
    ("", None),
    (None, None),
])
def test_description_parsing_edge_cases(desc, expected):
    from sharp.io_images import _mpp_from_description
    assert _mpp_from_description(desc) == expected

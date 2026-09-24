"""Tests for registration-quality metrics.

The load-bearing property: a correct overlay must score better than a shifted
or scrambled one, on every metric. A metric that fails that is worse than none.
"""
import numpy as np
import pytest
from scipy.ndimage import shift as ndshift

from sharp.alignment_qc import (
    dice_iou, edge_correlation, mutual_information,
    normalized_mutual_information, score_alignment, tissue_mask,
)


def _edge_rich(seed=0):
    """Structured, edge-rich image pair (many discs) -- realistic for tissue,
    unlike a single smooth blob which has no edges for edge_correlation."""
    rng = np.random.default_rng(seed)
    img = np.zeros((256, 256), dtype=np.float32)
    for _ in range(40):
        cy, cx = rng.integers(20, 236, 2)
        r = rng.integers(8, 24)
        yy, xx = np.ogrid[:256, :256]
        img[(yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2] += 1.0
    img = np.clip(img / img.max(), 0, 1).astype(np.float32)
    return img


def _synthetic_pair(seed=0, invert_moving=True):
    """A DAPI-like fixed image and a hematoxylin-like moving image of the SAME
    tissue: correlated structure, but inverted intensity (as the real
    modalities are), to make sure metrics survive the inversion."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    tissue = (
        np.exp(-((yy - 120) ** 2 + (xx - 130) ** 2) / (2 * 45.0 ** 2))
        + 0.7 * np.exp(-((yy - 170) ** 2 + (xx - 90) ** 2) / (2 * 30.0 ** 2))
    )
    tissue = tissue / tissue.max()
    nuclei = rng.random((256, 256)) < (0.15 * tissue)
    fixed = np.clip(tissue * 0.6 + nuclei * 0.4, 0, 1).astype(np.float32)   # DAPI: bright nuclei
    moving = tissue.copy()
    if invert_moving:
        moving = moving.max() - moving      # hematoxylin: inverted
    moving = np.clip(moving + 0.05 * rng.random((256, 256)), 0, 1).astype(np.float32)
    return fixed, moving


# --------------------------------------------------------------------------- #
# masks
# --------------------------------------------------------------------------- #
def test_tissue_mask_separates_foreground():
    fixed, _ = _synthetic_pair()
    m = tissue_mask(fixed)
    frac = m.mean()
    assert 0.02 < frac < 0.8       # some tissue, not the whole frame


def test_tissue_mask_handles_blank_image():
    assert tissue_mask(np.zeros((32, 32), np.float32)).sum() == 0


# --------------------------------------------------------------------------- #
# the key property: aligned beats misaligned
# --------------------------------------------------------------------------- #
def test_dice_drops_when_shifted():
    fixed, moving = _synthetic_pair()
    mf, mm = tissue_mask(fixed), tissue_mask(moving)
    aligned = dice_iou(mm, mf)["dice"]
    shifted_mask = tissue_mask(ndshift(moving, (40, 40), order=1))
    shifted = dice_iou(shifted_mask, mf)["dice"]
    assert aligned > shifted


def test_mutual_information_drops_when_shifted():
    fixed, moving = _synthetic_pair()
    aligned = mutual_information(fixed, moving)
    shifted = mutual_information(fixed, ndshift(moving, (40, 40), order=1))
    assert aligned > shifted


def test_mi_survives_intensity_inversion():
    """MI must score structural agreement even though moving is inverted."""
    fixed, moving = _synthetic_pair(invert_moving=True)
    # a plain correlation would be strongly negative; MI must still be high
    aligned = mutual_information(fixed, moving)
    scrambled = mutual_information(fixed, np.random.default_rng(1).random(fixed.shape).astype(np.float32))
    assert aligned > scrambled


def test_nmi_drops_when_shifted():
    fixed, moving = _synthetic_pair()
    aligned = normalized_mutual_information(fixed, moving)
    shifted = normalized_mutual_information(fixed, ndshift(moving, (35, 35), order=1))
    assert aligned > shifted


def test_edge_correlation_drops_when_shifted():
    img = _edge_rich()
    aligned = edge_correlation(img, img.copy())
    shifted = edge_correlation(img, ndshift(img, (25, 25), order=1))
    assert aligned > shifted


# --------------------------------------------------------------------------- #
# score_alignment end to end
# --------------------------------------------------------------------------- #
def test_score_alignment_perfect_vs_shifted():
    img = _edge_rich()
    good = score_alignment(img, img.copy(), fixed_method="otsu", moving_method="otsu")
    bad = score_alignment(img, ndshift(img, (45, 45), order=1),
                          fixed_method="otsu", moving_method="otsu")
    assert good.dice > bad.dice
    assert good.mutual_information > bad.mutual_information
    assert good.edge_correlation > bad.edge_correlation
    assert 0.0 <= good.overlap_frac <= 1.0


def test_score_alignment_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="share a"):
        score_alignment(np.zeros((10, 10), np.float32), np.zeros((10, 12), np.float32))


def test_score_dict_is_serializable():
    fixed, moving = _synthetic_pair()
    d = score_alignment(fixed, moving).to_dict()
    assert set(d) >= {"dice", "iou", "mutual_information", "nmi", "edge_correlation"}
    import json
    json.dumps(d)      # must not raise


def test_identical_images_score_near_perfect_dice():
    fixed, _ = _synthetic_pair()
    s = score_alignment(fixed, fixed, fixed_method="otsu", moving_method="otsu")
    assert s.dice > 0.98


# --------------------------------------------------------------------------- #
# disk-based scoring of completed runs
# --------------------------------------------------------------------------- #
def test_score_from_overlay_tiff_round_trip(tmp_path):
    """The overlay TIFF the pipeline writes must be scorable back."""
    import tifffile
    from sharp.qc import save_three_channel_tiff
    from sharp.alignment_qc import score_from_overlay_tiff

    img = _edge_rich()
    labels = np.zeros(img.shape, dtype=np.uint32)
    save_three_channel_tiff(tmp_path / "overlay_SYN.tif", img, img.copy(), labels)
    s = score_from_overlay_tiff(tmp_path / "overlay_SYN.tif")
    assert s is not None and s.dice > 0.9


def test_score_from_overlay_missing_returns_none(tmp_path):
    from sharp.alignment_qc import score_from_overlay_tiff
    assert score_from_overlay_tiff(tmp_path / "nope.tif") is None




# --------------------------------------------------------------------------- #
# capture footprint: H&E extends beyond the Xenium region
# --------------------------------------------------------------------------- #
def _captured_and_extra(seed=0):
    """DAPI covering a central region; H&E = that tissue PLUS extra outside it."""
    rng = np.random.default_rng(seed)
    H = W = 300
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def discs(s, n, region):
        r = np.random.default_rng(s)
        img = np.zeros((H, W), np.float32)
        for _ in range(n):
            cy = r.integers(region[0], region[1]); cx = r.integers(region[2], region[3])
            rad = r.integers(6, 16)
            img[(yy - cy) ** 2 + (xx - cx) ** 2 < rad ** 2] += 1
        return np.clip(img, 0, 1)

    captured = discs(seed + 1, 30, (60, 240, 60, 240))
    extra = discs(seed + 2, 15, (0, 60, 0, W))
    dapi = captured.astype(np.float32)
    hema = np.clip(captured + extra, 0, 1).astype(np.float32)
    return dapi, hema


def test_capture_footprint_is_solid_and_smaller_than_frame():
    from sharp.alignment_qc import capture_footprint
    dapi, _ = _captured_and_extra()
    fp = capture_footprint(dapi)
    assert 0.02 < fp.mean() < 0.9
    # filled: the footprint should have no interior holes
    from scipy import ndimage as ndi
    assert ndi.binary_fill_holes(fp).sum() == fp.sum()


def test_footprint_bounds_encloses_capture():
    from sharp.alignment_qc import capture_footprint, footprint_bounds
    dapi, _ = _captured_and_extra()
    b = footprint_bounds(capture_footprint(dapi))
    r0, r1, c0, c1 = b
    assert r0 < r1 and c0 < c1
    # capture region was rows ~60-240; bounds must sit within the frame
    assert 0 <= r0 and r1 <= 300






def test_save_work_canvases_writes_pyramidal_ome_with_pixel_size(tmp_path):
    """Canvases must be readable by QuPath at the right physical scale."""
    import re
    import numpy as np
    import tifffile
    from sharp.qc import save_work_canvases

    rng = np.random.default_rng(0)
    dna = rng.random((240, 320)).astype(np.float32)
    hema = rng.random((240, 320)).astype(np.float32)

    out = save_work_canvases(tmp_path, dna, hema, work_mpp=0.5)
    dapi_f = out / "dapi_work.ome.tif"
    he_f = out / "he_work.ome.tif"
    assert dapi_f.exists() and he_f.exists()

    with tifffile.TiffFile(dapi_f) as tf:
        series = tf.series[0]
        assert series.shape == (240, 320)
        assert len(series.levels) > 1, "must be pyramidal or QuPath crawls"
        mpp = re.search(r'PhysicalSizeX="([^"]+)"', tf.ome_metadata).group(1)
        assert float(mpp) == 0.5

    # the moving canvas must survive verbatim -- landmark coordinates are read
    # off these pixels
    assert np.array_equal(
        tifffile.imread(he_f), (np.clip(hema, 0, 1) * 255).astype(np.uint8)
    )


def test_fast_footprint_closing_is_identical_to_the_full_disk():
    """Decomposed + window-confined closing must equal closing(m, disk(r))."""
    from skimage.morphology import closing, disk
    from sharp.alignment_qc import _close_with_disk

    rng = np.random.default_rng(3)
    masks = []
    m = np.zeros((200, 180), bool)
    m[40:120, 30:150] = rng.random((80, 120)) < 0.3
    masks.append(m)                                             # interior
    m = np.zeros((200, 180), bool)
    m[:60, 120:] = rng.random((60, 60)) < 0.3
    masks.append(m)                                             # touches two edges
    m = np.zeros((200, 180), bool)
    m[10:30, 10:30] = True
    m[150:190, 140:175] = rng.random((40, 35)) < 0.2
    masks.append(m)                                             # far-apart pieces
    masks.append(rng.random((120, 140)) < 0.25)                # dense, all four edges
    m = np.zeros((90, 90), bool)
    m[0:3, :] = True
    m[:, -2:] = True
    masks.append(m)                                             # solid edge strips
    masks.append(np.zeros((50, 50), bool))                      # empty
    for i, m in enumerate(masks):
        for r in range(1, 21):
            assert np.array_equal(_close_with_disk(m, r), closing(m, disk(r))), (i, r)

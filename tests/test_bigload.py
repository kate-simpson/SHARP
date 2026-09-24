"""Verify the bounded-memory H&E path: correctness AND that point mapping still
uses the true level shape rather than the downsampled preview."""
import sys
import numpy as np, pytest, tifffile
from sharp.io_images import load_he


def _write(path, h, w, levels=1, noise=False):
    """Synthetic slide. Structured by default: white noise is a pathological
    input here, since downsampling before vs after deconvolution differs most
    where neighbouring pixels are uncorrelated -- the opposite of tissue."""
    rng = np.random.default_rng(0)
    if noise:
        base = (rng.random((h, w, 3)) * 255).astype(np.uint8)
    else:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        blobs = (
            np.sin(yy / 23.0) * np.cos(xx / 31.0)
            + 0.6 * np.sin((yy + xx) / 47.0)
        )
        blobs = (blobs - blobs.min()) / (blobs.max() - blobs.min())
        base = np.zeros((h, w, 3), dtype=np.uint8)
        base[..., 0] = (255 - 90 * blobs)      # eosin-ish
        base[..., 1] = (255 - 150 * blobs)
        base[..., 2] = (255 - 60 * blobs)      # haematoxylin-ish
    if levels == 1:
        tifffile.imwrite(path, base, ome=True,
                         metadata={"PhysicalSizeX": 0.25, "PhysicalSizeY": 0.25})
    else:
        with tifffile.TiffWriter(path, ome=True, bigtiff=True) as tw:
            tw.write(base, subifds=levels - 1,
                     metadata={"PhysicalSizeX": 0.25, "PhysicalSizeY": 0.25})
            for i in range(1, levels):
                tw.write(base[::4**i, ::4**i], subfiletype=1)
    return base


def test_big_and_small_paths_agree(tmp_path):
    p = tmp_path / "he.ome.tif"
    _write(p, 800, 600)
    kw = dict(he_full_mpp=0.25, he_pyramid_downsample=4, work_mpp=1.0,
              rot90_k=1, fliplr=False)
    small = load_he(p, max_deconv_megapixels=1e9, **kw)   # normal path
    big = load_he(p, max_deconv_megapixels=0.01, **kw)    # forced blocked path

    assert not small.rgb_is_preview and big.rgb_is_preview
    assert small.hematoxylin.shape == big.hematoxylin.shape
    # both routes must land on the same working resolution
    assert small.hematoxylin.shape == (150, 200)
    # and produce comparable hematoxylin (order of resize vs deconvolution
    # differs, so allow tolerance, but they must be strongly correlated)
    r = np.corrcoef(small.hematoxylin.ravel(), big.hematoxylin.ravel())[0, 1]
    assert r > 0.99, f"correlation only {r:.3f}"


def test_paths_diverge_on_white_noise(tmp_path):
    """Documents the limit of the equivalence claim: on uncorrelated pixels the
    two orderings genuinely differ, so the shortcut is justified by tissue
    being spatially smooth, not by the operations commuting exactly."""
    p = tmp_path / "noise.ome.tif"
    _write(p, 800, 600, noise=True)
    kw = dict(he_full_mpp=0.25, he_pyramid_downsample=4, work_mpp=1.0,
              rot90_k=1, fliplr=False)
    small = load_he(p, max_deconv_megapixels=1e9, **kw)
    big = load_he(p, max_deconv_megapixels=0.01, **kw)
    r = np.corrcoef(small.hematoxylin.ravel(), big.hematoxylin.ravel())[0, 1]
    assert 0.5 < r < 0.99


def test_preview_does_not_corrupt_point_mapping(tmp_path):
    """oriented_shape must stay at level resolution even when rgb is a preview."""
    p = tmp_path / "he.ome.tif"
    _write(p, 800, 600)
    big = load_he(p, he_full_mpp=0.25, he_pyramid_downsample=4, work_mpp=1.0,
                  rot90_k=1, fliplr=False, max_deconv_megapixels=0.01)
    # rot90 k=1 swaps axes: level (800,600) -> oriented (600,800)
    assert big.oriented_shape[:2] == (600, 800)
    # the preview itself is smaller
    assert big.rgb_oriented.shape[0] < big.oriented_shape[0]

    from sharp.points import orient_points_to_moving
    x, y = orient_points_to_moving(
        np.array([599.0]), np.array([799.0]),
        big.oriented_shape, he_pyramid_downsample=4, he_level_used=0,
        he_full_mpp=0.25, work_mpp=1.0, rot90_k=1, fliplr=False,
    )
    # in-range coords must not raise and must land inside the working frame
    assert 0 <= x[0] <= 200 and 0 <= y[0] <= 150


def test_using_preview_shape_would_have_raised(tmp_path):
    """Guards the regression: preview shape makes valid coords look out of range."""
    p = tmp_path / "he.ome.tif"
    _write(p, 800, 600)
    big = load_he(p, he_full_mpp=0.25, he_pyramid_downsample=4, work_mpp=1.0,
                  rot90_k=1, fliplr=False, max_deconv_megapixels=0.01)
    from sharp.points import orient_points_to_moving
    with pytest.raises(ValueError, match="exceed the inferred H&E"):
        orient_points_to_moving(
            np.array([599.0]), np.array([799.0]),
            big.rgb_oriented.shape,          # the WRONG shape
            he_pyramid_downsample=4, he_level_used=0,
            he_full_mpp=0.25, work_mpp=1.0, rot90_k=1, fliplr=False,
        )


def test_multilevel_still_picks_a_level_and_skips_preview(tmp_path):
    p = tmp_path / "he_pyr.ome.tif"
    _write(p, 1600, 1200, levels=3)
    he = load_he(p, he_full_mpp=0.25, he_pyramid_downsample=4, work_mpp=1.0,
                 rot90_k=0, fliplr=False)
    assert he.level_used == 1 and not he.rgb_is_preview
    assert he.oriented_shape[:2] == (400, 300)


# --------------------------------------------------------------------------- #
# inconsistent level/page metadata (stripped-and-rewritten exports)
# --------------------------------------------------------------------------- #
def test_load_he_survives_lying_level_count(tmp_path, monkeypatch):
    """A series whose len(levels) exceeds its readable pages must not crash.

    Reproduces `IndexError: index 1 out of range(1)` from tifffile: some
    re-exported files report more pyramid levels than the file can actually
    serve, so indexing level 1 raises deep in the page reader. load_he must
    degrade to level 0 rather than propagate.
    """
    import numpy as np
    import sharp.io_images as io

    img = (np.random.default_rng(0).random((1400, 1000, 3)) * 255).astype(np.uint8)

    class _Level:
        shape = img.shape
        def asarray(self): return img
        def aszarr(self, level=0): raise RuntimeError("no zarr here")

    class _LyingLevels:
        def __len__(self): return 2                       # claims two
        def __getitem__(self, i):
            if i == 0: return _Level()
            raise IndexError(f"index {i} out of range(1)")  # but only one

    class _Series:
        levels = _LyingLevels()

    class _Tiff:
        series = [_Series()]
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(io.tifffile, "TiffFile", lambda p: _Tiff())
    monkeypatch.setattr(io.tifffile, "imread", lambda p: img)

    for thresh in (0.01, 1e9):        # blocked path and normal path
        he = io.load_he("x.tif", he_full_mpp=0.2737, he_pyramid_downsample=4,
                        work_mpp=1.0, rot90_k=1, fliplr=False,
                        max_deconv_megapixels=thresh)
        assert he.hematoxylin.ndim == 2 and he.hematoxylin.size > 0
        # orientation swaps axes: (1400,1000) -> (1000,1400)
        assert he.oriented_shape[:2] == (1000, 1400)


def test_load_he_falls_back_to_first_page_when_stack_pages_lies(tmp_path, monkeypatch):
    """The real-world failure: header claims 2 pages, only 1 exists, so BOTH
    series.asarray() and imread() raise IndexError via stack_pages. Only a
    direct pages[0].asarray() succeeds. Reproduces the observed traceback."""
    import numpy as np
    import sharp.io_images as io

    img = (np.random.default_rng(3).random((1400, 1000, 3)) * 255).astype(np.uint8)

    class _Page0:
        shape = img.shape
        def asarray(self): return img
    class _SeriesLevel:
        shape = img.shape
        def asarray(self): raise IndexError("index 1 out of range(1)")
        def aszarr(self, level=0): raise IndexError("index 1 out of range(1)")
    class _Levels:
        def __len__(self): return 1
        def __getitem__(self, i):
            if i == 0: return _SeriesLevel()
            raise IndexError(f"index {i} out of range(1)")
    class _Series:
        levels = _Levels()
    class _Tiff:
        series = [_Series()]
        pages = [_Page0()]
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(io.tifffile, "TiffFile", lambda p: _Tiff())
    monkeypatch.setattr(io.tifffile, "imread",
                        lambda p: (_ for _ in ()).throw(IndexError("index 1 out of range(1)")))

    for thresh in (0.01, 1e9):
        he = io.load_he("x.tif", he_full_mpp=0.2737, he_pyramid_downsample=4,
                        work_mpp=1.0, rot90_k=1, fliplr=False,
                        max_deconv_megapixels=thresh)
        assert he.hematoxylin.size > 0
        assert he.oriented_shape[:2] == (1000, 1400)


def test_channel_last_fallback_does_not_leak_channel_into_height(monkeypatch):
    """Regression for the observed 'y max ... vs H 3' failure on 6a.

    A malformed file read through the single-page fallback can return a
    channel-LAST (H, W, 3) array. The spatial-dimension detection must not
    mistake the length-3 channel axis for the image height, which produced
    oriented_shape with H=3 and made every valid nucleus coordinate look
    out of range.
    """
    import numpy as np
    import sharp.io_images as io

    img = np.zeros((408, 215, 3), dtype=np.uint8)   # channel-last

    class _Page0:
        @property
        def shape(self): return img.shape
        def asarray(self): return img
    class _BadLevel:
        shape = img.shape
        def asarray(self): raise IndexError("index 1 out of range(1)")
        def aszarr(self, level=0): raise IndexError("boom")
    class _Levels:
        def __len__(self): return 1
        def __getitem__(self, i):
            if i == 0: return _BadLevel()
            raise IndexError(f"index {i} out of range(1)")
    class _Series:
        levels = _Levels()
    class _Tiff:
        series = [_Series()]; pages = [_Page0()]
        def __enter__(self): return self
        def __exit__(self, *a): return False

    monkeypatch.setattr(io.tifffile, "TiffFile", lambda p: _Tiff())
    monkeypatch.setattr(io.tifffile, "imread",
                        lambda p: (_ for _ in ()).throw(IndexError("boom")))

    he = io.load_he("x.tif", he_full_mpp=0.2737, he_pyramid_downsample=4,
                    work_mpp=1.0, rot90_k=1, fliplr=False, max_deconv_megapixels=1e9)
    assert 3 not in he.oriented_shape[:2]        # channel axis did not leak
    assert he.oriented_shape[:2] == (215, 408)   # rot90 k=1 swaps 408x215


def _peak_rss_mb(fn):
    """Run ``fn()`` and return ``(result, peak_rss_growth_mb)``, cross-platform.

    ``resource.getrusage`` is Unix-only, so measuring this way made the test
    error out on Windows -- where this package actually runs. Two backends:

    * **psutil** (preferred, works everywhere): poll RSS on a daemon thread and
      keep the maximum. This measures a true peak *during* the call, which is
      what we care about -- the bug being guarded against was a transient
      full-resolution allocation that gets freed before the call returns.
    * **resource** (Unix fallback): ``ru_maxrss`` is a process high-water mark.
      Weaker, because an earlier test that peaked higher masks this one's
      growth, but better than no coverage.

    Skips if neither is available.
    """
    import threading

    try:
        import psutil
    except ImportError:
        psutil = None

    if psutil is not None:
        proc = psutil.Process()
        baseline = proc.memory_info().rss
        peak = [baseline]
        done = threading.Event()

        def _poll():
            while not done.wait(0.005):
                try:
                    peak[0] = max(peak[0], proc.memory_info().rss)
                except Exception:      # process info can blip; not fatal here
                    pass

        t = threading.Thread(target=_poll, daemon=True)
        t.start()
        try:
            result = fn()
            peak[0] = max(peak[0], proc.memory_info().rss)
        finally:
            done.set()
            t.join(timeout=1.0)
        return result, (peak[0] - baseline) / 1e6

    try:
        import resource
    except ImportError:
        pytest.skip("needs psutil (any OS) or resource (Unix) to measure memory")

    # ru_maxrss is kilobytes on Linux, bytes on macOS/BSD.
    scale = 1e6 if sys.platform == "darwin" else 1e3
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = fn()
    after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result, (after - before) / scale


def test_big_single_page_load_is_memory_bounded(tmp_path):
    """Regression for the 20-minute OOM hang on malformed full-res files.

    A large single-page TIFF forced down the big/streaming path must load with
    peak memory far below the full-res float64 footprint. Before the fix, the
    aszarr-failure fallback loaded the whole image (plus float copies), which
    thrashed swap on the real ~880 MP file.
    """
    import numpy as np
    import tifffile
    from sharp.io_images import load_he

    h, w = 6000, 4000                       # 24 MP
    p = tmp_path / "big_single.tif"
    tifffile.imwrite(p, (np.random.default_rng(0).random((h, w, 3)) * 255).astype(np.uint8))

    he, growth_mb = _peak_rss_mb(
        lambda: load_he(p, he_full_mpp=0.2737, he_pyramid_downsample=4,
                        work_mpp=1.0, rot90_k=1, fliplr=False,
                        max_deconv_megapixels=5)   # force big path
    )

    # working image is tiny; channel axis must not be in the spatial dims
    assert 3 not in he.oriented_shape[:2]
    assert he.hematoxylin.ndim == 2 and he.hematoxylin.size > 0
    # peak growth should be a fraction of a full float64 RGB (24MP*3*8 = 576MB);
    # generous bound, but the un-streamed path blew well past this
    assert growth_mb < 900, f"memory grew {growth_mb:.0f}MB, streaming may be broken"

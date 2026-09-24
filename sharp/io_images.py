"""Loading and preprocessing of CosMx and H&E imagery."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import tifffile
import zarr
from skimage import exposure, transform
from skimage.color import rgb2hed


# --------------------------------------------------------------------------- #
# small numeric helpers
# --------------------------------------------------------------------------- #
def percentile_normalize(img: np.ndarray, lo: float = 1, hi: float = 99) -> np.ndarray:
    """Clip to the [lo, hi] percentile range and rescale to [0, 1]."""
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a + 1e-8), 0, 1).astype(np.float32)


def pad_to(img: np.ndarray, height: int, width: int, dtype=None) -> np.ndarray:
    """Zero-pad (top-left anchored) or crop an image to ``(height, width)``."""
    if dtype is None:
        dtype = img.dtype
    out = np.zeros((height, width), dtype=dtype)
    h, w = min(height, img.shape[0]), min(width, img.shape[1])
    out[:h, :w] = img[:h, :w]
    return out


def choose_zarr_level(group: zarr.hierarchy.Group, base_mpp: float, work_mpp: float) -> int:
    """Pick the pyramid level whose mpp is closest to ``work_mpp``."""
    desired = int(np.round(np.log2(work_mpp / base_mpp)))
    available = sorted((int(k) for k in group.array_keys()))
    return max(available[0], min(desired, available[-1]))


# --------------------------------------------------------------------------- #
# CosMx DNA + labels
# --------------------------------------------------------------------------- #
@dataclass
class CosmxImages:
    """CosMx DNA and stitched-labels arrays at working resolution."""

    dna: np.ndarray            # float32, [0, 1] normalized
    labels: np.ndarray         # uint32 Szudzik-paired labels
    level_used: int
    src_mpp: float


def load_cosmx(
    dna_zarr: Path,
    labels_zarr: Path,
    cosmx_mpp: float,
    work_mpp: float,
) -> CosmxImages:
    """Load CosMx DNA and stitched labels, resampled to ``work_mpp``.

    DNA is bilinearly resampled (anti-aliased) then percentile-normalized.
    Labels are nearest-neighbor resampled with NO anti-aliasing so the integer
    Szudzik-paired values are preserved exactly.
    """
    z_dna = zarr.open(str(dna_zarr), mode="r")
    z_lbl = zarr.open(str(labels_zarr), mode="r")

    level = choose_zarr_level(z_dna, cosmx_mpp, work_mpp)
    src_mpp = cosmx_mpp * (2 ** level)

    dna_src = np.squeeze(z_dna[str(level)][:]).astype(np.float32)
    labels_src = np.squeeze(z_lbl[str(level)][:]).astype(np.uint32)
    if dna_src.shape != labels_src.shape:
        raise ValueError(
            f"DNA {dna_src.shape} != labels {labels_src.shape} at level {level}"
        )

    scale = src_mpp / work_mpp
    new_shape = (
        int(round(dna_src.shape[0] * scale)),
        int(round(dna_src.shape[1] * scale)),
    )
    dna = transform.resize(
        dna_src, new_shape, order=1, anti_aliasing=True, preserve_range=True
    ).astype(np.float32)
    labels = transform.resize(
        labels_src, new_shape, order=0, anti_aliasing=False, preserve_range=True
    ).astype(np.uint32)
    dna = percentile_normalize(dna)

    return CosmxImages(dna=dna, labels=labels, level_used=level, src_mpp=src_mpp)


def dna_label_overlap(dna: np.ndarray, labels: np.ndarray, dna_thresh: float = 0.05) -> float:
    """Fraction of DNA-tissue pixels that fall on a labeled cell (alignment QC)."""
    dna_tissue = dna > dna_thresh
    lbl_tissue = labels > 0
    return float((dna_tissue & lbl_tissue).sum() / max(dna_tissue.sum(), 1))


# --------------------------------------------------------------------------- #
# H&E pyramid -> oriented hematoxylin
# --------------------------------------------------------------------------- #
@dataclass
class HEImages:
    """Oriented H&E RGB and the working-resolution hematoxylin channel."""

    rgb_oriented: np.ndarray   # uint8 (H, W, 3), oriented to the ST frame
    hematoxylin: np.ndarray    # float32 [0, 1] at work_mpp
    src_mpp: float             # mpp of the chosen pyramid level
    level_used: int
    # Oriented shape AT THE CHOSEN LEVEL. Normally equal to
    # ``rgb_oriented.shape``, but on very large single-level files
    # ``rgb_oriented`` is a downsampled preview while this stays authoritative.
    # Point mapping must use this, never the preview's shape.
    oriented_shape: Optional[Tuple[int, ...]] = None
    # True when ``rgb_oriented`` is a preview rather than full level resolution.
    rgb_is_preview: bool = False


def _orient(arr: np.ndarray, rot90_k: int, fliplr: bool) -> np.ndarray:
    out = np.rot90(arr, k=rot90_k, axes=(0, 1))
    if fliplr:
        out = np.fliplr(out)
    return out



# Above this many megapixels, converting an RGB level to float and running stain
# deconvolution on it is not viable: rgb2hed returns float64, so an 878 MP level
# needs ~21 GB for that array alone, before intermediates. Large single-level
# exports (no pyramid to fall back to) hit this routinely.
MAX_DECONV_MEGAPIXELS = 120.0


def _downsample_page_blocked(
    path: Path,
    out_shape: Tuple[int, int],
    block_rows: int = 2048,
) -> np.ndarray:
    """Downsample page 0 of a TIFF to ``out_shape`` in row blocks.

    For malformed files where the zarr interface is unavailable, this streams
    the single real page through tifffile's page-level ``asarray(maxworkers=1)``
    without ever holding the full-resolution image plus float copies in memory
    at once -- the condition that caused out-of-memory thrashing (a 20-minute
    "stuck" load) on the malformed variants.

    tifffile decodes a page as a whole, so to truly stream we read the page's
    zarr view if it exposes one; otherwise we decode once but immediately
    downsample and free, which still avoids the extra float64 blow-ups.
    """
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        # Try a page-level zarr store first (streams without full decode).
        store = None
        try:
            store = page.aszarr()
        except Exception:
            store = None

        if store is not None:
            import zarr
            arr = zarr.open(store, mode="r")
            H, W = arr.shape[0], arr.shape[1]
            out_h, out_w = out_shape
            out = np.zeros((out_h, out_w, 3), dtype=np.float32)
            edges = np.unique(np.round(
                np.linspace(0, H, max(int(np.ceil(H / block_rows)), 1) + 1)
            ).astype(int))
            dst = np.round(edges / H * out_h).astype(int)
            for i in range(len(edges) - 1):
                r0, r1 = int(edges[i]), int(edges[i + 1])
                d0, d1 = int(dst[i]), int(dst[i + 1])
                if r1 <= r0 or d1 <= d0:
                    continue
                band = np.asarray(arr[r0:r1])
                band = np.squeeze(band)
                if band.ndim == 2:
                    band = np.stack([band] * 3, axis=-1)
                if band.ndim == 3 and band.shape[0] in (3, 4) and band.shape[-1] not in (3, 4):
                    band = np.moveaxis(band, 0, -1)
                if band.shape[-1] == 4:
                    band = band[..., :3]
                out[d0:d1] = transform.resize(
                    band.astype(np.float32) / 255.0, (d1 - d0, out_w, 3),
                    order=1, anti_aliasing=False, preserve_range=True,
                ).astype(np.float32)
                del band
            try:
                store.close()
            except Exception:
                pass
            return out

        # No page zarr: decode once, downsample, free immediately. Still avoids
        # the float64 rgb2hed blow-up (that happens later, post-downsample).
        arr = np.squeeze(page.asarray())
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.moveaxis(arr, 0, -1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        small = transform.resize(
            arr.astype(np.float32) / 255.0, (out_shape[0], out_shape[1], 3),
            order=1, anti_aliasing=False, preserve_range=True,
        ).astype(np.float32)
        del arr
        return small


def _downsample_rgb_blocked(
    series,
    out_shape: Tuple[int, int],
    block_rows: int = 4096,
) -> np.ndarray:
    """Downsample a huge RGB level to ``out_shape`` without materializing it.

    Reads the level in horizontal bands through tifffile's zarr interface,
    resizes each band, and assembles the result, so peak memory is set by the
    band size rather than the whole image.
    """
    import tifffile as _tf

    store = series.aszarr(level=0) if hasattr(series, "aszarr") else None
    if store is None:
        raise RuntimeError("tifffile zarr interface unavailable")

    import zarr

    arr = zarr.open(store, mode="r")
    H, W = arr.shape[0], arr.shape[1]
    out_h, out_w = out_shape
    out = np.zeros((out_h, out_w, 3), dtype=np.float32)

    row_edges = np.linspace(0, H, num=max(int(np.ceil(H / block_rows)), 1) + 1)
    row_edges = np.unique(np.round(row_edges).astype(int))
    # map source row bands onto destination row bands consistently
    dst_edges = np.round(row_edges / H * out_h).astype(int)

    for i in range(len(row_edges) - 1):
        r0, r1 = int(row_edges[i]), int(row_edges[i + 1])
        d0, d1 = int(dst_edges[i]), int(dst_edges[i + 1])
        if r1 <= r0 or d1 <= d0:
            continue
        band = np.asarray(arr[r0:r1])
        if band.ndim == 2:
            band = np.stack([band] * 3, axis=-1)
        if band.shape[0] in (3, 4) and band.ndim == 3 and band.shape[-1] not in (3, 4):
            band = np.moveaxis(band, 0, -1)
        if band.shape[-1] == 4:
            band = band[..., :3]
        band = band.astype(np.float32) / 255.0
        out[d0:d1] = transform.resize(
            band, (d1 - d0, out_w, 3), order=1,
            anti_aliasing=False, preserve_range=True,
        ).astype(np.float32)
        del band

    try:
        store.close()
    except Exception:
        pass
    return out


def _read_first_page_rgb(path: Path) -> np.ndarray:
    """Read page 0 of a TIFF directly, bypassing series/level/page-count logic.

    Last-resort reader for files whose header claims more pages than exist:
    tifffile's ``series.asarray`` and ``imread`` both route through
    ``stack_pages``, which iterates the declared page count and raises
    ``IndexError`` when a page is missing. ``pages[0].asarray()`` touches only
    the one real page, so it succeeds where the others cannot. Returns an
    (H, W, 3) uint8 array.
    """
    with tifffile.TiffFile(path) as tif:
        arr = tif.pages[0].asarray()
    arr = np.squeeze(arr)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.moveaxis(arr, 0, -1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return arr


def _spatial_hw(shape):
    """(height, width) of a level shape, whatever the channel layout."""
    dims = tuple(int(d) for d in shape)
    if len(dims) == 2:
        return dims[0], dims[1]
    axes = [d for d in dims if d not in (3, 4)]
    if len(axes) >= 2:
        return axes[0], axes[1]
    largest = sorted(dims, reverse=True)[:2]
    return largest[0], largest[1]


def load_he(
    he_pyramid: Path,
    he_full_mpp: float,
    he_pyramid_downsample: int,
    work_mpp: float,
    rot90_k: int = 1,
    fliplr: bool = True,
    max_deconv_megapixels: float = MAX_DECONV_MEGAPIXELS,
) -> HEImages:
    """Load the H&E pyramid, orient it, and extract a normalized hematoxylin
    channel resampled to ``work_mpp``.

    For levels larger than ``max_deconv_megapixels``, the RGB is downsampled to
    the working resolution in bands *before* stain deconvolution, rather than
    deconvolving at full resolution and downsampling after. This keeps peak
    memory bounded on large single-level exports, which otherwise need tens of
    gigabytes purely for the float64 array ``rgb2hed`` returns. The hematoxylin
    result is equivalent for registration purposes -- deconvolution is
    per-pixel and commutes with area averaging up to interpolation error.
    """
    with tifffile.TiffFile(he_pyramid) as tif:
        series = tif.series[0]
        # Some exports (especially ones that "stripped metadata" and rewrote the
        # file) produce a series whose level/page bookkeeping is inconsistent:
        # len(series.levels) reports more than the file can actually serve, and
        # indexing a level triggers tifffile's "index N out of range" deep in
        # the page reader. Probe the real number of readable levels defensively.
        try:
            n_levels = len(series.levels)
        except Exception:
            n_levels = 1
        best_level, best_diff = 0, np.inf
        for i in range(n_levels):
            eff = he_full_mpp * (he_pyramid_downsample ** i)
            if abs(eff - work_mpp) < best_diff:
                best_diff, best_level = abs(eff - work_mpp), i

        # Resolve the chosen level's shape, degrading gracefully to level 0 and
        # then to the whole-file imread if the level machinery is unreliable.
        level = None
        level_shape = None
        for candidate in (best_level, 0):
            try:
                level = series.levels[candidate]
                level_shape = tuple(level.shape)
                best_level = candidate
                break
            except Exception:
                continue
        # The level's pixel size assumes each level divides by
        # he_pyramid_downsample. That is an assumption about the file, and a
        # wrong one rescales the H&E silently, so check it against the actual
        # level shapes (Hamamatsu and Aperio pyramids do not all step by 4).
        if best_level > 0:
            try:
                base_h, _ = _spatial_hw(series.levels[0].shape)
                lvl_h0, _ = _spatial_hw(level_shape)
                measured = base_h / float(lvl_h0)
            except Exception:
                measured = None
            assumed = float(he_pyramid_downsample) ** best_level
            if measured and abs(measured / assumed - 1.0) > 0.02:
                per_level = measured ** (1.0 / best_level)
                raise ValueError(
                    f"{Path(he_pyramid).name}: level {best_level} is "
                    f"{measured:.3g}x smaller than level 0, but "
                    f"he_pyramid_downsample={he_pyramid_downsample} implies "
                    f"{assumed:.3g}x. Using the configured value would rescale "
                    f"the H&E by {measured / assumed:.3g}x against the platform "
                    f"image. Set he_pyramid_downsample={per_level:.6g} "
                    f"(rounded: {round(per_level)}) for this file."
                )
        he_src_mpp = he_full_mpp * (he_pyramid_downsample ** best_level)

        # Spatial dims of this level, whatever the channel layout. Some files --
        # especially ones read through the single-page fallback -- report shapes
        # where the channel axis is NOT axis 0, so keying only on level_shape[0]
        # can mistake the 3-channel axis for the height (giving H=3). Instead,
        # drop any axis of length 3 or 4 and treat the two largest remaining
        # axes as (H, W).
        _ls = tuple(int(d) for d in level_shape)
        if len(_ls) == 2:
            lvl_h, lvl_w = _ls
        else:
            spatial = [d for d in _ls if d not in (3, 4)]
            if len(spatial) >= 2:
                # preserve order: the two axes that aren't the channel axis
                axes = [d for d in _ls if d not in (3, 4)][:2]
                lvl_h, lvl_w = axes[0], axes[1]
            else:
                # degenerate (e.g. a genuine 3-4 px dimension); fall back to the
                # two largest axes so we never pick the channel count as height
                largest = sorted(_ls, reverse=True)[:2]
                lvl_h, lvl_w = largest[0], largest[1]
        megapixels = lvl_h * lvl_w / 1e6

        scale = he_src_mpp / work_mpp
        work_h, work_w = int(round(lvl_h * scale)), int(round(lvl_w * scale))

        big = megapixels > max_deconv_megapixels
        if big:
            rgb_small = None
            # 1. preferred: stream bands through the zarr interface
            try:
                rgb_small = _downsample_rgb_blocked(level, (work_h, work_w))
            except Exception:
                rgb_small = None
            # 2. zarr failed (malformed pyramid): stream the single page in row
            #    blocks so we never hold the full-res image in RAM. Loading it
            #    whole here is what caused out-of-memory thrashing on malformed
            #    files -- a full-res H&E is gigabytes, plus float copies.
            if rgb_small is None:
                try:
                    rgb_small = _downsample_page_blocked(
                        he_pyramid, (work_h, work_w)
                    )
                except Exception:
                    rgb_small = None
            # 3. last resort: whole-image read (small files only)
            if rgb_small is None:
                arr = None
                for reader in (
                    lambda: level.asarray(),
                    lambda: tifffile.imread(he_pyramid),
                    lambda: _read_first_page_rgb(he_pyramid),
                ):
                    try:
                        arr = reader()
                        break
                    except Exception:
                        continue
                if arr is None:
                    raise RuntimeError(f"could not read any pixels from {he_pyramid}")
                arr = np.squeeze(arr)
                if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
                    arr = np.moveaxis(arr, 0, -1)
                if arr.ndim == 2:
                    arr = np.stack([arr] * 3, axis=-1)
                if arr.shape[-1] == 4:
                    arr = arr[..., :3]
                rgb_small = transform.resize(
                    arr.astype(np.float32) / 255.0, (work_h, work_w, 3),
                    order=1, anti_aliasing=False, preserve_range=True,
                ).astype(np.float32)
                del arr
            he_rgb = (rgb_small * 255).astype(np.uint8)
        else:
            he_rgb = None
            for reader in (
                lambda: level.asarray(),
                lambda: tifffile.imread(he_pyramid),
                lambda: _read_first_page_rgb(he_pyramid),
            ):
                try:
                    he_rgb = reader()
                    break
                except Exception:
                    continue
            if he_rgb is None:
                raise RuntimeError(f"could not read any pixels from {he_pyramid}")
            he_rgb = np.squeeze(he_rgb)
            if he_rgb.ndim == 3 and he_rgb.shape[0] in (3, 4) and he_rgb.shape[-1] not in (3, 4):
                he_rgb = np.moveaxis(he_rgb, 0, -1)
            if he_rgb.ndim == 2:
                he_rgb = np.stack([he_rgb] * 3, axis=-1)
            if he_rgb.shape[-1] == 4:
                he_rgb = he_rgb[..., :3]

    he_rgb_oriented = _orient(he_rgb, rot90_k, fliplr)
    # the authoritative level shape, oriented -- point mapping depends on this
    oriented_level_shape = (
        _orient(np.empty((lvl_h, lvl_w), dtype=np.uint8), rot90_k, fliplr).shape + (3,)
    )

    # hematoxylin via Ruifrok stain matrix
    he_float = he_rgb_oriented.astype(np.float32) / 255.0
    hematoxylin = rgb2hed(he_float)[..., 0].astype(np.float32)
    del he_float
    h_norm = exposure.rescale_intensity(
        hematoxylin,
        in_range=(np.percentile(hematoxylin, 1), np.percentile(hematoxylin, 99)),
        out_range=(0, 1),
    ).astype(np.float32)
    del hematoxylin

    if big:
        # already at working resolution
        h_work = percentile_normalize(h_norm)
    else:
        scale = he_src_mpp / work_mpp
        new_shape = (
            int(round(h_norm.shape[0] * scale)),
            int(round(h_norm.shape[1] * scale)),
        )
        h_work = percentile_normalize(transform.resize(
            h_norm, new_shape, order=1, anti_aliasing=True, preserve_range=True
        ).astype(np.float32))

    return HEImages(
        rgb_oriented=he_rgb_oriented,
        hematoxylin=h_work,
        src_mpp=he_src_mpp,
        level_used=best_level,
        oriented_shape=oriented_level_shape,
        rgb_is_preview=big,
    )


# --------------------------------------------------------------------------- #
# common-canvas padding
# --------------------------------------------------------------------------- #
def pad_to_common_canvas(
    dna: np.ndarray,
    hematoxylin: np.ndarray,
    labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]:
    """Pad DNA, hematoxylin, and labels to a shared canvas (the max of all
    three in each dimension).

    Returns the three padded arrays plus the ``(H, W)`` canvas shape. Using the
    max shape avoids silently cropping H&E when it is larger than DNA.
    """
    H = max(dna.shape[0], hematoxylin.shape[0], labels.shape[0])
    W = max(dna.shape[1], hematoxylin.shape[1], labels.shape[1])
    dna_p = pad_to(dna, H, W, np.float32)
    h_p = pad_to(hematoxylin, H, W, np.float32)
    lbl_p = pad_to(labels, H, W, np.uint32)
    return dna_p, h_p, lbl_p, (H, W)


# --------------------------------------------------------------------------- #
# extra CosMx channels (PanCK, Membrane, ...) for QC overlays
# --------------------------------------------------------------------------- #
def load_cosmx_channel(
    channel_zarr: Path,
    level: int,
    src_mpp: float,
    work_mpp: float,
    target_shape: Tuple[int, int],
) -> np.ndarray:
    """Load an arbitrary CosMx channel at ``level``, resample to ``work_mpp``,
    percentile-normalize, and pad/crop to ``target_shape``.
    """
    z = zarr.open(str(channel_zarr), mode="r")
    arr = np.squeeze(z[str(level)][:]).astype(np.float32)
    scale = src_mpp / work_mpp
    new_shape = (int(round(arr.shape[0] * scale)), int(round(arr.shape[1] * scale)))
    arr = transform.resize(
        arr, new_shape, order=1, anti_aliasing=True, preserve_range=True
    ).astype(np.float32)
    arr = percentile_normalize(arr)
    return pad_to(arr, target_shape[0], target_shape[1], np.float32)


# --------------------------------------------------------------------------- #
# declared pixel size of an H&E pyramid
# --------------------------------------------------------------------------- #
def _mpp_from_description(desc: Optional[str]) -> Optional[float]:
    """Pull microns-per-pixel out of a vendor ImageDescription string.

    Aperio ``.svs`` files carry a pipe-delimited header rather than OME-XML or
    TIFF resolution tags, so neither of the standard paths sees it::

        Aperio Image Library v11.2.1
        46000x32914 [0,100 ...] JPEG/RGB Q=30|AppMag = 20|MPP = 0.4990|...

    Missing this is why a perfectly well-formed .svs read as "declares nothing"
    while OpenSlide-based tools found its resolution without trouble.
    """
    if not desc:
        return None
    import re
    m = re.search(r"\bMPP\s*=\s*([0-9]*\.?[0-9]+)", desc, re.IGNORECASE)
    if m:
        try:
            val = float(m.group(1))
            if 0.001 < val < 100:          # sanity: microns, not nm or mm
                return val
        except ValueError:
            pass
    return None


def _mpp_from_openslide(path: Path) -> Optional[float]:
    """Ask OpenSlide, which understands vendor formats this package does not."""
    try:
        import openslide
    except ImportError:
        return None
    try:
        with openslide.OpenSlide(str(path)) as slide:
            val = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
            if val is not None:
                val = float(val)
                if 0.001 < val < 100:
                    return val
    except Exception:
        return None
    return None


def read_he_pixel_size_detail(path: Path):
    """``(mpp, source)`` -- the declared pixel size and where it came from.

    ``source`` is one of ``"ome-xml"``, ``"aperio-description"``,
    ``"tiff-resolution"``, ``"openslide"``, or ``None``. Knowing which matters:
    a value from the vendor header is the scanner's own, while one derived from
    TIFF resolution tags may have been written by whatever exported the file.
    """
    import re

    try:
        with tifffile.TiffFile(path) as tif:
            ome = tif.ome_metadata
            tags = tif.pages[0].tags

            if ome:
                m = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', ome)
                if m:
                    val = float(m.group(1))
                    unit_m = re.search(r'PhysicalSizeXUnit="([^"]+)"', ome)
                    unit = unit_m.group(1) if unit_m else "\u00b5m"
                    # normalize the handful of units that actually show up
                    if unit in ("\u00b5m", "um", "micron", "microns", None):
                        return val, "ome-xml"
                    if unit == "nm":
                        return val / 1000.0, "ome-xml"
                    if unit == "mm":
                        return val * 1000.0, "ome-xml"
                    return val, "ome-xml"

            # Vendor header (Aperio .svs and friends).
            desc_tag = tags.get("ImageDescription")
            val = _mpp_from_description(desc_tag.value if desc_tag else None)
            if val is not None:
                return val, "aperio-description"

            xres = tags.get("XResolution")
            runit = tags.get("ResolutionUnit")
            if xres is not None:
                num, den = xres.value
                if num:
                    per_unit = num / den
                    code = int(runit.value) if runit is not None else 2
                    if code == 3:      # centimetre
                        return 1e4 / per_unit, "tiff-resolution"
                    if code == 2:      # inch
                        return 25400.0 / per_unit, "tiff-resolution"
    except Exception:
        pass

    val = _mpp_from_openslide(path)
    if val is not None:
        return val, "openslide"
    return None, None


def read_he_pixel_size(path: Path) -> Optional[float]:
    """Read the microns-per-pixel an H&E file declares about itself.

    Checks, in order: OME-XML ``PhysicalSizeX``, the vendor ImageDescription
    header (where Aperio ``.svs`` keeps ``MPP``), the baseline TIFF resolution
    tags, and finally OpenSlide if it is installed. Returns ``None`` when the
    file declares nothing anywhere, in which case the caller must supply
    ``he_full_mpp`` explicitly -- guessing it silently rescales every
    coordinate in the pipeline.

    Worth calling per file rather than once per batch: exports of the same
    slide routinely differ in the last few decimal places, and scanner-derived
    values differ from converted ones outright. Use
    :func:`read_he_pixel_size_detail` when you need to know which source won.
    """
    return read_he_pixel_size_detail(path)[0]

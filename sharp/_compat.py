"""Shims for third-party APIs whose meaning changed across versions."""

from __future__ import annotations

import inspect
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=None)
def _accepts_max_size(func) -> bool:
    try:
        return "max_size" in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def remove_objects_smaller_than(mask, size: int, connectivity: int = 1) -> np.ndarray:
    """Drop connected foreground objects of fewer than ``size`` pixels.

    scikit-image 0.26 replaced ``min_size`` ("smaller than") with ``max_size``
    ("at most"), and in 0.26 the deprecated ``min_size`` already behaves like
    ``max_size``. Asking for "fewer than ``size``" explicitly gives the same
    result on every version, without deprecation warnings.
    """
    from skimage.morphology import remove_small_objects

    mask = np.asarray(mask, dtype=bool)
    if size <= 1:                       # nothing is smaller than one pixel
        return mask.copy()
    if _accepts_max_size(remove_small_objects):
        return remove_small_objects(mask, max_size=size - 1, connectivity=connectivity)
    return remove_small_objects(mask, min_size=size, connectivity=connectivity)


def fill_holes_smaller_than(mask, size: int, connectivity: int = 1) -> np.ndarray:
    """Fill background holes of fewer than ``size`` pixels (see above)."""
    from skimage.morphology import remove_small_holes

    mask = np.asarray(mask, dtype=bool)
    if size <= 1:
        return mask.copy()
    if _accepts_max_size(remove_small_holes):
        return remove_small_holes(mask, max_size=size - 1, connectivity=connectivity)
    return remove_small_holes(mask, area_threshold=size, connectivity=connectivity)

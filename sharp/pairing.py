"""Szudzik (un)pairing for CosMx stitched-label integers.

The stitcher encodes each cell's ``(fov, cell)`` pair as a single integer via
Szudzik pairing. These functions invert that encoding (closed-form, exact) so
label-image values can be turned back into CosMx ``cell_ID`` strings.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def unpair_szudzik(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized Szudzik unpairing.

    Parameters
    ----------
    z:
        Array-like of non-negative paired integers (e.g. stitched label values).

    Returns
    -------
    (fov, cell):
        Two integer arrays of the same shape as ``z``. A value of ``0`` (the
        background label) maps to ``(0, 0)``.
    """
    z = np.asarray(z, dtype=np.int64)
    zflr = np.floor(np.sqrt(z)).astype(np.int64)
    diff = z - zflr * zflr
    fov = np.where(diff < zflr, diff, zflr)
    cell = np.where(diff < zflr, zflr, diff - zflr)
    # background label -> (0, 0)
    fov = np.where(z == 0, 0, fov)
    cell = np.where(z == 0, 0, cell)
    return fov, cell


def pair_szudzik(fov: np.ndarray, cell: np.ndarray) -> np.ndarray:
    """Vectorized Szudzik pairing (inverse of :func:`unpair_szudzik`)."""
    fov = np.asarray(fov, dtype=np.int64)
    cell = np.asarray(cell, dtype=np.int64)
    return np.where(fov >= cell, fov * fov + fov + cell, fov + cell * cell)


def build_cell_ids(
    labvals: np.ndarray,
    slide_id: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode label values into ``(fov, cell, cell_id)`` arrays.

    Parameters
    ----------
    labvals:
        Integer label values read from the stitched labels image.
    slide_id:
        Slide index that prefixes the ``cell_ID`` string
        (``c_<slide>_<fov>_<cell>``).

    Returns
    -------
    (fovs, cells, cell_ids):
        ``fovs`` and ``cells`` are integer arrays; ``cell_ids`` is an object
        array of strings with ``None`` wherever ``labval == 0``.
    """
    labvals = np.asarray(labvals, dtype=np.int64)
    fovs, cells = unpair_szudzik(labvals)
    cell_ids = np.empty(labvals.shape, dtype=object)
    for i, lv in enumerate(labvals):
        cell_ids[i] = f"c_{slide_id}_{fovs[i]}_{cells[i]}" if lv > 0 else None
    return fovs, cells, cell_ids

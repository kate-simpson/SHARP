"""Label-value decoding, abstracted over platform.

Every platform reduces to the same contract: a label raster whose integer
values identify segmented cells, plus a rule for turning those integers back
into the platform's own ``cell_ID``. The two rules currently implemented are:

* :class:`SzudzikDecoder` -- CosMx. The stitcher encodes ``(fov, cell)`` as a
  single integer via Szudzik pairing, so the decode is closed-form and also
  recovers the FOV number.
* :class:`LookupDecoder` -- Xenium. There is no pre-made label raster, so
  :func:`sharp.xenium.rasterize_boundaries` assigns sequential integers
  while rasterizing polygons and hands back the ``{int: cell_id}`` map. The
  decode is a dictionary lookup, and there is no FOV concept.

Both return a DataFrame with the same columns, so everything downstream --
label reading, metadata joins, QC composition -- is platform-agnostic. The
``fov`` column is present but all-null for platforms without FOVs; code that
needs it should check :attr:`LabelDecoder.has_fov` rather than sniffing for
nulls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .pairing import build_cell_ids


class LabelDecoder:
    """Base class: turn label-image integers into ``cell_ID`` strings."""

    #: Whether ``decode`` populates a meaningful ``fov`` column.
    has_fov: bool = False
    #: Short name recorded in the run manifest.
    encoding: str = "abstract"

    def decode(self, labvals: np.ndarray) -> pd.DataFrame:
        """Decode label values into a frame with ``cell_ID`` (+ optional ``fov``).

        Implementations must map the background value ``0`` to a null
        ``cell_ID`` and must return one row per input value, in input order.
        """
        raise NotImplementedError

    def n_cells(self, labels: np.ndarray) -> int:
        """Total number of distinct cells present in a label raster."""
        return int(np.unique(labels[labels > 0]).size)


@dataclass
class SzudzikDecoder(LabelDecoder):
    """CosMx: invert the stitcher's Szudzik pairing of ``(fov, cell)``."""

    slide_id: int = 1
    has_fov: bool = field(default=True, init=False)
    encoding: str = field(default="szudzik", init=False)

    def decode(self, labvals: np.ndarray) -> pd.DataFrame:
        fovs, cells, cell_ids = build_cell_ids(np.asarray(labvals), self.slide_id)
        return pd.DataFrame(
            {
                "fov": fovs,
                "cell_local": cells,
                "cell_ID": pd.Series(cell_ids, dtype=object),
            }
        )


@dataclass
class LookupDecoder(LabelDecoder):
    """Xenium (and any polygon-rasterized platform): dictionary lookup.

    Parameters
    ----------
    int_to_cell_id:
        Map from raster integer to the platform's native ``cell_id``. Produced
        by the rasterizer so the mapping and the raster can never drift apart.
    """

    int_to_cell_id: Dict[int, str]
    has_fov: bool = field(default=False, init=False)
    encoding: str = field(default="sequential-lookup", init=False)

    def decode(self, labvals: np.ndarray) -> pd.DataFrame:
        labvals = np.asarray(labvals, dtype=np.int64)
        lut = self.int_to_cell_id
        cell_ids = np.empty(labvals.shape, dtype=object)
        for i, lv in enumerate(labvals):
            cell_ids[i] = lut.get(int(lv)) if lv > 0 else None
        return pd.DataFrame(
            {
                "fov": np.full(labvals.shape, np.nan),
                "cell_local": labvals,
                "cell_ID": pd.Series(cell_ids, dtype=object),
            }
        )

    def n_cells(self, labels: np.ndarray) -> int:
        # The map is authoritative: it counts cells that were rasterized even
        # if a tiny polygon lost all its pixels at working resolution.
        return len(self.int_to_cell_id)


def decoder_for(config, int_to_cell_id: Optional[Dict[int, str]] = None) -> LabelDecoder:
    """Build the right decoder for ``config.platform``."""
    platform = getattr(config, "platform", "cosmx")
    if platform == "cosmx":
        return SzudzikDecoder(slide_id=config.slide_id)
    if platform == "xenium":
        if int_to_cell_id is None:
            raise ValueError(
                "Xenium decoding needs the {int: cell_id} map produced by "
                "sharp.xenium.rasterize_boundaries()."
            )
        return LookupDecoder(int_to_cell_id=int_to_cell_id)
    raise ValueError(f"Unknown platform: {platform!r} (expected 'cosmx' or 'xenium')")

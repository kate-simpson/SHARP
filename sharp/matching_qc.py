"""Cell-matching quality over the capture footprint, and the checks on it.

The plain match rate uses every detected H&E nucleus as its denominator, but
nuclei outside the region the instrument imaged cannot match anything, however
good the registration. The rates here use the fair denominator: the nuclei
whose warped position falls inside the capture footprint
(:func:`sharp.alignment_qc.capture_footprint`).

* :func:`match_metrics_in_footprint` -- the nucleus-side rates, ``pct_matched``
  and ``pct_1to1`` (the protocol's headline), and, given the number of cells,
  the cell-side rate against its ceiling.
* :func:`induced_offset_response` -- the positive control for the matching
  layer: the one-to-one rate must fall when a known offset is applied.
* :func:`centroid_distance` -- how far each one-to-one nucleus sits from the
  centroid of the platform segment it landed in, in micrometres.
* :func:`label_stats` -- per-label pixel counts and centroids of a label
  raster in one bounded-memory pass, shared by the above.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

X_COL, Y_COL = "warped_x_workpx", "warped_y_workpx"


# --------------------------------------------------------------------------- #
# matching rates
# --------------------------------------------------------------------------- #
@dataclass
class FootprintMatchMetrics:
    n_nuclei_total: int
    n_nuclei_in_footprint: int
    frac_nuclei_in_footprint: float
    n_matched: int
    pct_matched: float                  # of in-footprint nuclei
    n_cells_hit: int
    n_1to1: int
    pct_1to1: float                     # of in-footprint nuclei: the headline
    # for comparison: the same rates over ALL nuclei (the old denominator)
    pct_matched_all: float
    pct_1to1_all: float
    # cell side, filled only when the number of platform cells is known
    n_cells: Optional[int] = None
    pct_cells_hit: Optional[float] = None       # cells receiving >= 1 nucleus
    pct_cells_1to1: Optional[float] = None      # cells receiving exactly one
    pct_cells_ceiling: Optional[float] = None   # min(100, in-footprint nuclei / cells)
    pct_of_ceiling: Optional[float] = None      # pct_cells_1to1 as a share of the ceiling

    def to_dict(self) -> Dict:
        return asdict(self)


def nuclei_in_footprint(final: pd.DataFrame, footprint: np.ndarray) -> np.ndarray:
    """Boolean mask over rows of ``final``: is each nucleus inside the footprint?

    Uses the warped working-pixel coordinates, which share the footprint's
    frame. Nuclei whose coordinates fall outside the image bounds (rare, from
    edge warps) count as outside the footprint.
    """
    if X_COL not in final.columns or Y_COL not in final.columns:
        raise ValueError(
            f"matched frame lacks {X_COL}/{Y_COL}; needs the warped coordinates "
            "written by the pipeline."
        )
    H, W = footprint.shape
    x = np.rint(final[X_COL].to_numpy()).astype(int)
    y = np.rint(final[Y_COL].to_numpy()).astype(int)
    in_bounds = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    inside = np.zeros(len(final), dtype=bool)
    inside[in_bounds] = footprint[y[in_bounds], x[in_bounds]]
    return inside


def match_metrics_in_footprint(
    final: pd.DataFrame,
    footprint: np.ndarray,
    n_cells: Optional[int] = None,
) -> FootprintMatchMetrics:
    """Matching quality over only the nuclei inside the footprint.

    ``n_cells`` is the number of cells in the platform's label raster. Given
    it, the cell-side rates are filled in as well: the share of cells that
    received exactly one in-footprint nucleus, and its ceiling. A run can give
    one nucleus each to at most as many cells as it has nuclei, so with fewer
    nuclei than cells the ceiling is ``n_nuclei_in_footprint / n_cells``.
    """
    n_total = len(final)
    inside = nuclei_in_footprint(final, footprint)
    n_in = int(inside.sum())

    def _per_cell(df: pd.DataFrame) -> pd.Series:
        return df.dropna(subset=["cell_ID"]).groupby("cell_ID").size()

    pc_in = _per_cell(final.loc[inside])
    pc_all = _per_cell(final)
    n_match, n_hit, n_1to1 = int(pc_in.sum()), int(pc_in.size), int((pc_in == 1).sum())
    all_match, all_1to1 = int(pc_all.sum()), int((pc_all == 1).sum())

    denom = max(n_in, 1)
    denom_all = max(n_total, 1)
    m = FootprintMatchMetrics(
        n_nuclei_total=n_total,
        n_nuclei_in_footprint=n_in,
        frac_nuclei_in_footprint=round(n_in / denom_all, 4),
        n_matched=n_match,
        pct_matched=round(100 * n_match / denom, 2),
        n_cells_hit=n_hit,
        n_1to1=n_1to1,
        pct_1to1=round(100 * n_1to1 / denom, 2),
        pct_matched_all=round(100 * all_match / denom_all, 2),
        pct_1to1_all=round(100 * all_1to1 / denom_all, 2),
    )
    if n_cells:
        n_cells = int(n_cells)
        cells_1to1 = 100.0 * n_1to1 / n_cells
        ceiling = min(100.0, 100.0 * n_in / n_cells)
        m.n_cells = n_cells
        m.pct_cells_hit = round(100.0 * n_hit / n_cells, 2)
        m.pct_cells_1to1 = round(cells_1to1, 2)
        m.pct_cells_ceiling = round(ceiling, 2)
        m.pct_of_ceiling = round(100.0 * cells_1to1 / ceiling, 2) if ceiling > 0 else None
    return m


# --------------------------------------------------------------------------- #
# label raster statistics
# --------------------------------------------------------------------------- #
@dataclass
class LabelStats:
    """Per-label statistics of a label raster (label 0 is background)."""

    ids: np.ndarray        # label values present, sorted, int64
    area_px: np.ndarray    # pixels per label
    cy: np.ndarray         # centroid row, in pixel-index coordinates
    cx: np.ndarray         # centroid column

    @property
    def n(self) -> int:
        return int(self.ids.size)

    def index_of(self, values) -> np.ndarray:
        """Position of each value in ``ids``, or -1 where it is absent."""
        v = np.asarray(values, dtype=np.int64)
        if self.ids.size == 0:
            return np.full(v.shape, -1, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self.ids, v), self.ids.size - 1)
        return np.where(self.ids[pos] == v, pos, -1)

    def mean_equivalent_diameter_um(self, mpp: float) -> Optional[float]:
        """Mean diameter of the circle with each label's area, in micrometres."""
        if not self.n:
            return None
        return float(np.mean(2.0 * np.sqrt(self.area_px / np.pi)) * mpp)


def label_stats(labels: np.ndarray, block_rows: int = 256) -> LabelStats:
    """Pixel count and centroid of every label, in one pass over ``labels``.

    Works in horizontal blocks, so memory stays bounded on whole-slide rasters,
    where ``np.unique(labels[labels > 0])`` would materialize and sort every
    foreground pixel at once. Centroids are in the same pixel-index coordinates
    as the pipeline's warped centroids.
    """
    parts = []
    for r0 in range(0, labels.shape[0], block_rows):
        blk = labels[r0:r0 + block_rows]
        rr, cc = np.nonzero(blk)
        if rr.size == 0:
            continue
        u, inv = np.unique(blk[rr, cc].astype(np.int64), return_inverse=True)
        inv = inv.ravel()
        parts.append((
            u,
            np.bincount(inv, minlength=u.size),
            np.bincount(inv, weights=rr + r0, minlength=u.size),
            np.bincount(inv, weights=cc, minlength=u.size),
        ))
    if not parts:
        empty = np.empty(0)
        return LabelStats(np.empty(0, np.int64), np.empty(0, np.int64), empty, empty)
    ids, inv = np.unique(np.concatenate([p[0] for p in parts]), return_inverse=True)
    inv = inv.ravel()

    def _sum(k):
        return np.bincount(inv, weights=np.concatenate([p[k] for p in parts]),
                           minlength=ids.size)

    area = _sum(1)
    return LabelStats(ids=ids, area_px=area.astype(np.int64),
                      cy=_sum(2) / area, cx=_sum(3) / area)


# --------------------------------------------------------------------------- #
# the induced-offset control
# --------------------------------------------------------------------------- #
def induced_offset_response(
    warped_df: pd.DataFrame,
    labels: np.ndarray,
    decoder,
    footprint: np.ndarray,
    work_mpp: float,
    offsets_um: Sequence[float] = (0.0, 2.0, 5.0, 10.0),
    n_cells: Optional[int] = None,
) -> pd.DataFrame:
    """Recompute the in-footprint rates with a known offset added to every
    warped centroid (along x), one row per offset.

    This is a positive control for the matching layer rather than a measure of
    the registration: a correct run is stable at 2 um and falls substantially
    by 10 um. A rate that does not fall means nuclei are landing 1:1 by chance
    -- sparse tissue, or assignment targets too large to resolve cells.
    ``warped_df`` is the recovered-centroid table from :func:`warp_centroids`.
    """
    from .points import build_final_dataframe, decode_cell_ids, read_labvals

    rows = []
    for off in offsets_um:
        shifted = warped_df.copy()
        shifted[X_COL] = shifted[X_COL] + float(off) / work_mpp
        df_o = decode_cell_ids(read_labvals(shifted, labels), decoder)
        m = match_metrics_in_footprint(build_final_dataframe(df_o), footprint,
                                       n_cells=n_cells)
        rows.append({
            "offset_um": float(off),
            "pct_matched": m.pct_matched,
            "pct_1to1": m.pct_1to1,
            "pct_cells_1to1": m.pct_cells_1to1,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# centroid distance
# --------------------------------------------------------------------------- #
@dataclass
class CentroidDistance:
    """Separation between one-to-one nuclei and their platform segment centroids.

    ``reference`` says what the platform's label raster segments: ``"nucleus"``
    (Xenium with nucleus boundaries) gives the protocol's nucleus-to-nucleus
    distance; ``"cell"`` (CosMx, or Xenium with cell boundaries) measures to
    the whole-cell centroid, which overstates it, since a nucleus need not sit
    at the centre of its cell.
    """

    reference: str
    n_pairs: int
    median_um: Optional[float] = None
    q25_um: Optional[float] = None
    q75_um: Optional[float] = None
    p99_um: Optional[float] = None
    mean_cell_diameter_um: Optional[float] = None
    threshold_um: Optional[float] = None          # half the mean cell diameter
    frac_within_threshold: Optional[float] = None
    distances_um: Optional[np.ndarray] = None     # one per pair; not serialized

    def to_dict(self) -> Dict:
        return {k: getattr(self, k) for k in (
            "reference", "n_pairs", "median_um", "q25_um", "q75_um", "p99_um",
            "mean_cell_diameter_um", "threshold_um", "frac_within_threshold",
        )}


def centroid_distance(
    final: pd.DataFrame,
    footprint: np.ndarray,
    labels: Optional[np.ndarray] = None,
    work_mpp: float = 1.0,
    *,
    stats: Optional[LabelStats] = None,
    mean_cell_diameter_um: Optional[float] = None,
    reference: str = "cell",
) -> CentroidDistance:
    """Distance from each one-to-one nucleus to the centroid of the platform
    segment it landed in, over the nuclei inside the footprint.

    Pairs are the nuclei counted by ``pct_1to1``: inside the footprint and the
    only such nucleus on their segment. Distances are in micrometres. Given
    ``mean_cell_diameter_um``, the protocol's criterion is evaluated too: the
    share of pairs closer than half the mean cell diameter (expected > 99%).
    Pass ``stats`` from :func:`label_stats` to avoid another pass over
    ``labels``.
    """
    if stats is None:
        if labels is None:
            raise ValueError("centroid_distance needs `labels` or precomputed `stats`")
        stats = label_stats(labels)
    lab = final["labVal"].to_numpy(dtype=np.int64)
    cand = nuclei_in_footprint(final, footprint) & (lab > 0)
    vals, counts = np.unique(lab[cand], return_counts=True)
    sel = cand & np.isin(lab, vals[counts == 1])
    idx = stats.index_of(lab[sel])
    ok = idx >= 0
    x = final[X_COL].to_numpy(dtype=float)[sel][ok]
    y = final[Y_COL].to_numpy(dtype=float)[sel][ok]
    d = np.hypot(x - stats.cx[idx[ok]], y - stats.cy[idx[ok]]) * float(work_mpp)

    out = CentroidDistance(reference=reference, n_pairs=int(d.size), distances_um=d,
                           mean_cell_diameter_um=mean_cell_diameter_um)
    if d.size:
        q25, med, q75, p99 = np.percentile(d, [25, 50, 75, 99])
        out.median_um, out.q25_um = round(float(med), 3), round(float(q25), 3)
        out.q75_um, out.p99_um = round(float(q75), 3), round(float(p99), 3)
        if mean_cell_diameter_um:
            out.threshold_um = round(float(mean_cell_diameter_um) / 2.0, 3)
            out.frac_within_threshold = round(float((d < out.threshold_um).mean()), 4)
    return out

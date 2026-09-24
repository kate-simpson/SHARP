"""Unified nucleus-annotation loader.

The pipeline matches platform cells against nuclei from one of two sources:

  - ``"hovernext"`` (default): Hover-Next segmentation, either run via inference
    or adopted from an existing output directory.
  - ``"points"``: a table of nucleus centroids written by any other detector
    (CSV, TSV or Parquet), read by :func:`sharp.points.load_points`.

``load_nuclei(config)`` dispatches on ``config.annotation_source`` and returns a
DataFrame with a normalized schema -- ``x``, ``y``, ``nucleus_class``,
``nucleus_id``, ``source`` -- keeping every original column and adding
``hovernext_class`` / ``hovernext_id`` aliases, which the warping and QC steps
key on.
"""
from __future__ import annotations

import pandas as pd

NUCLEUS_CLASS_COL = "nucleus_class"
NUCLEUS_ID_COL = "nucleus_id"
EMIT_LEGACY_COLUMNS = True


def load_nuclei(config, *, verbose: bool = False) -> pd.DataFrame:
    """Load nucleus centroids per ``config.annotation_source``.

    Returns a normalized DataFrame (``x``, ``y``, ``nucleus_class``,
    ``nucleus_id``, ``source``) with all original columns preserved and the
    ``hovernext_*`` aliases attached.
    """
    src = getattr(config, "annotation_source", "hovernext")

    if src == "hovernext":
        # hovernext_dir must already be resolved by the caller (the pipeline
        # resolves inference/adopt before calling here). We import lazily.
        from .points import load_hovernext
        hovernext_dir = getattr(config, "_resolved_hovernext_dir", None) \
            or config.hovernext_dir
        df = load_hovernext(hovernext_dir, getattr(config, "hn_class_files", None))
        df = df.rename(columns={"hovernext_class": NUCLEUS_CLASS_COL})
        if "hovernext_id" in df.columns:
            df = df.rename(columns={"hovernext_id": NUCLEUS_ID_COL})
        df["source"] = "hovernext"

    elif src == "points":
        path = getattr(config, "points_path", None)
        if path is None:
            raise ValueError(
                "annotation_source='points' but config.points_path is None"
            )
        from .points import load_points
        df = load_points(
            path,
            x_col=getattr(config, "points_x_col", "x"),
            y_col=getattr(config, "points_y_col", "y"),
            class_col=getattr(config, "points_class_col", None),
            id_col=getattr(config, "points_id_col", None),
        )
        if verbose:
            print(f"  {len(df):,} nuclei read from {path}")

    else:
        raise ValueError(
            f"unknown annotation_source {src!r}; expected 'hovernext' or 'points'"
        )

    for col in ("x", "y", NUCLEUS_CLASS_COL, NUCLEUS_ID_COL):
        if col not in df.columns:
            raise KeyError(
                f"{src} loader produced no {col!r} column; columns were "
                f"{list(df.columns)}"
            )

    if EMIT_LEGACY_COLUMNS:
        if "hovernext_class" not in df.columns:
            df["hovernext_class"] = df[NUCLEUS_CLASS_COL]
        if "hovernext_id" not in df.columns:
            df["hovernext_id"] = df[NUCLEUS_ID_COL]

    return df.reset_index(drop=True)

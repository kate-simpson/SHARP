"""Nucleus-source dispatch: Hover-Next or a points table."""
from types import SimpleNamespace

import pandas as pd
import pytest


def _points_cfg(path, **kw):
    base = dict(annotation_source="points", points_path=path, points_x_col="x",
                points_y_col="y", points_class_col=None, points_id_col=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _centroid_export(path):
    """The shape of a centroid table exported from an instance-mask detector:
    full-resolution x/y, a class, an object id, and extra per-object columns."""
    pd.DataFrame({
        "x": [10.0, 20.0], "y": [30.0, 40.0],
        "cell_class": ["lymphocyte", "plasma"], "channel": [5, 9],
        "object_id": ["lymphocyte_7", "plasma_3"], "object_label": [7, 3],
        "n_pixels": [100, 120], "x_mask": [5.0, 10.0], "y_mask": [15.0, 20.0],
    }).to_csv(path, index=False)
    return path


def test_points_branch_reads_a_centroid_export(tmp_path):
    from sharp.nuclei import load_nuclei
    p = _centroid_export(tmp_path / "centroids.csv")
    df = load_nuclei(_points_cfg(p, points_class_col="cell_class",
                                 points_id_col="object_id"))
    for col in ("x", "y", "nucleus_class", "nucleus_id", "source"):
        assert col in df.columns
    assert list(df["nucleus_id"]) == ["lymphocyte_7", "plasma_3"]
    assert list(df["nucleus_class"]) == ["lymphocyte", "plasma"]
    assert (df["hovernext_class"] == df["nucleus_class"]).all()
    assert (df["hovernext_id"] == df["nucleus_id"]).all()
    assert set(df["source"]) == {"points"}
    assert {"n_pixels", "x_mask", "channel"} <= set(df.columns)   # extras kept
    assert list(df["x"]) == [10.0, 20.0]      # full-res x, not the mask-level one


def test_points_missing_path():
    from sharp.nuclei import load_nuclei
    with pytest.raises(ValueError):
        load_nuclei(SimpleNamespace(annotation_source="points", points_path=None))


def test_unknown_source():
    from sharp.nuclei import load_nuclei
    with pytest.raises(ValueError):
        load_nuclei(SimpleNamespace(annotation_source="banana"))


def test_config_accepts_points_source_and_coerces_path(tmp_path):
    from sharp import RegistrationConfig
    cfg = RegistrationConfig(annotation_source="points",
                             points_path=str(tmp_path / "c.csv"),
                             points_class_col="cell_class")
    assert cfg.points_path == tmp_path / "c.csv"


def test_config_rejects_unknown_source():
    from sharp import RegistrationConfig
    with pytest.raises(ValueError, match="annotation_source"):
        RegistrationConfig(annotation_source="banana")

"""load_points: read nucleus centroids from any detector's table."""
import warnings

import numpy as np
import pandas as pd
import pytest

from sharp import load_points


def _write(tmp_path, name, **cols):
    p = tmp_path / name
    df = pd.DataFrame(cols)
    if name.endswith(".parquet"):
        df.to_parquet(p)
    else:
        df.to_csv(p, index=False, sep="\t" if name.endswith(".tsv") else ",")
    return p


def test_unclassified_table_gets_default_label_and_generated_ids(tmp_path):
    p = _write(tmp_path, "n.csv", x=[1.0, 2.0, 3.0], y=[4.0, 5.0, 6.0])
    df = load_points(p)
    assert list(df["nucleus_class"]) == ["nucleus"] * 3
    assert list(df["nucleus_id"]) == ["pt_0", "pt_1", "pt_2"]
    assert list(df["hovernext_id"]) == list(df["nucleus_id"])
    assert set(df["source"]) == {"points"}


def test_custom_coordinate_columns_become_x_and_y(tmp_path):
    p = _write(tmp_path, "n.csv", cx=[10.5, 20.5], cy=[30.5, 40.5], cell_type=["a", "b"])
    df = load_points(p, x_col="cx", y_col="cy", class_col="cell_type")
    assert df["x"].tolist() == [10.5, 20.5] and df["y"].tolist() == [30.5, 40.5]
    assert df["x"].dtype == np.float64
    assert df["cx"].tolist() == [10.5, 20.5]              # original kept
    assert df["hovernext_class"].tolist() == ["a", "b"]


def test_refuses_to_overwrite_an_existing_x_column(tmp_path):
    # e.g. asking for mask-level coordinates when full-res x/y are present
    p = _write(tmp_path, "n.csv", x=[1.0], y=[2.0], x_mask=[0.5], y_mask=[1.0])
    with pytest.raises(ValueError, match="already has a 'x' column"):
        load_points(p, x_col="x_mask", y_col="y_mask")


def test_missing_column_is_named(tmp_path):
    p = _write(tmp_path, "n.csv", x=[1.0], y=[2.0])
    with pytest.raises(KeyError, match="cell_class"):
        load_points(p, class_col="cell_class")


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_points(tmp_path / "absent.csv")


def test_tsv_by_extension(tmp_path):
    p = _write(tmp_path, "n.tsv", x=[1.0, 2.0], y=[3.0, 4.0])
    assert len(load_points(p)) == 2


def test_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    p = _write(tmp_path, "n.parquet", x=[1.0, 2.0], y=[3.0, 4.0])
    assert len(load_points(p)) == 2


def test_rows_without_coordinates_are_dropped_with_a_warning(tmp_path):
    p = tmp_path / "n.csv"
    p.write_text("x,y\n1,2\n,5\nabc,7\n3,4\n")
    with pytest.warns(UserWarning, match="dropping 2 row"):
        df = load_points(p)
    assert df[["x", "y"]].values.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert list(df["nucleus_id"]) == ["pt_0", "pt_1"]      # renumbered densely


def test_no_usable_rows_is_an_error(tmp_path):
    p = tmp_path / "n.csv"
    p.write_text("x,y\n,\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="no usable centroids"):
            load_points(p)


def test_missing_class_becomes_the_unclassified_label(tmp_path):
    p = _write(tmp_path, "n.csv", x=[1.0, 2.0], y=[3.0, 4.0], cls=["a", None])
    df = load_points(p, class_col="cls", unclassified_label="unknown")
    assert df["nucleus_class"].tolist() == ["a", "unknown"]


def test_duplicate_ids_warn_but_are_kept(tmp_path):
    p = _write(tmp_path, "n.csv", x=[1.0, 2.0], y=[3.0, 4.0], oid=[7, 7])
    with pytest.warns(UserWarning, match="duplicate"):
        df = load_points(p, id_col="oid")
    assert df["nucleus_id"].tolist() == ["7", "7"]

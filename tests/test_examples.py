"""The example scripts: quickstart configs and the pixel-size check."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

EX = Path(__file__).resolve().parents[1] / "examples"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _he(path, h=800, w=1000):
    tifffile.imwrite(path, np.zeros((h, w, 3), np.uint8))
    return path


def _cosmx_run(tmp_path):
    rs = tmp_path / "run" / "RunSummary"
    rs.mkdir(parents=True)
    # FOV origins span 2.0 x 1.5 mm; plus one 0.5 mm FOV -> 2.5 x 2.0 mm imaged
    pd.DataFrame({"fov": [1, 2, 3], "x_mm": [0.0, 1.0, 2.0], "y_mm": [0.0, 1.5, 0.5]}
                 ).to_csv(rs / "R_FOV_Locations.csv", index=False)
    return tmp_path / "run"


def test_pixel_size_check_flags_an_impossible_value(tmp_path, capsys):
    mod = _load("check_he_pixel_size")
    he = _he(tmp_path / "he.tif")
    rc = mod.main([str(he), "--cosmx-run", str(_cosmx_run(tmp_path)), "--assumed", "0.25"])
    out = capsys.readouterr().out
    assert rc == 1 and "IMPOSSIBLE" in out
    assert "at least 2.5000 um/px" in out          # 2.5 mm over 1000 px


def test_pixel_size_check_accepts_a_consistent_value(tmp_path, capsys):
    mod = _load("check_he_pixel_size")
    he = _he(tmp_path / "he.tif")
    rc = mod.main([str(he), "--cosmx-run", str(_cosmx_run(tmp_path)), "--assumed", "3.0"])
    assert rc == 0 and "consistent" in capsys.readouterr().out


def test_pixel_size_check_reads_the_xenium_morphology_extent(tmp_path, capsys):
    from sharp.xenium import MORPHOLOGY_CANDIDATES

    mod = _load("check_he_pixel_size")
    he = _he(tmp_path / "he.tif")
    xdir = tmp_path / "xenium"
    morph = xdir / MORPHOLOGY_CANDIDATES[0]
    morph.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(morph, np.zeros((400, 600), np.uint16))
    (xdir / "experiment.xenium").write_text(json.dumps({"pixel_size": 1.0}))
    rc = mod.main([str(he), "--xenium-dir", str(xdir)])
    out = capsys.readouterr().out
    assert rc == 0 and "at least 0.6000 um/px" in out   # 600 um over 1000 px
    assert "10x = 1.0" in out                           # finest setting >= the bound

"""affine_only: off by default; when on, it warns and the batch passes it through."""
import warnings

import pandas as pd
import pytest

from sharp import RegistrationConfig
from sharp.config import AFFINE_ONLY_WARNING


def test_syn_runs_by_default_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cfg = RegistrationConfig()
    assert cfg.affine_only is False


def test_enabling_affine_only_warns_with_the_agreed_message():
    with pytest.warns(UserWarning) as rec:
        cfg = RegistrationConfig(affine_only=True)
    assert cfg.affine_only is True
    assert [str(w.message) for w in rec] == [AFFINE_ONLY_WARNING]
    assert AFFINE_ONLY_WARNING == (
        "SyN, the final step in the registration cascade, has been disabled. "
        "This is not recommended as some regions may remain unaligned after affine.")


def test_run_batch_passes_affine_only_to_every_sample(tmp_path, monkeypatch):
    import sharp.batch as batch

    pd.DataFrame([
        {"sample_ID": "S1", "HE_ID": "a.tif", "experiment": "E", "original_cosmx_ID": "S1"},
    ]).to_csv(tmp_path / "m.csv", index=False)
    (tmp_path / "HE_Images").mkdir()
    for d in ("CellStatsDir", "RunSummary"):
        (tmp_path / "S1" / d).mkdir(parents=True)
    (tmp_path / "HE_Images" / "a.tif").write_bytes(b"x")

    seen = {}
    real_build = batch.build_config

    def spy(paths, **kw):
        seen["affine_only"] = kw["affine_only"]
        return real_build(paths, **kw)

    monkeypatch.setattr(batch, "build_config", spy)
    with pytest.warns(UserWarning, match="SyN, the final step"):
        batch.run_batch(
            manifest_path=tmp_path / "m.csv", root=tmp_path,
            cosmx_subdir=".", ndpi_subdir="HE_Images", output_root=tmp_path / "out",
            he_full_mpp=0.25, affine_only=True, dry_run=True, verbose=False,
        )
    assert seen == {"affine_only": True}

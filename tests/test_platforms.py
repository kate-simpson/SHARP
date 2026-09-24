"""load_platform(config) for CosMx reads the zarr paths from the config."""
from types import SimpleNamespace

import numpy as np
import pytest


def _fake_loader(seen):
    def load_cosmx(dna, labels, cosmx_mpp, work_mpp):
        seen["paths"] = (dna, labels)
        return SimpleNamespace(dna=np.zeros((4, 4), np.float32),
                               labels=np.zeros((4, 4), np.uint32),
                               level_used=0, src_mpp=0.12)
    return load_cosmx


def test_cosmx_paths_come_from_the_config(tmp_path, monkeypatch):
    import sharp.io_images as io
    from sharp import RegistrationConfig, load_platform

    seen = {}
    monkeypatch.setattr(io, "load_cosmx", _fake_loader(seen))
    cfg = RegistrationConfig(platform="cosmx", cosmx_zarr_dna=tmp_path / "DNA",
                             cosmx_zarr_labels=tmp_path / "labels")
    st = load_platform(cfg)
    assert seen["paths"] == (tmp_path / "DNA", tmp_path / "labels")
    assert st.platform == "cosmx"


def test_explicit_paths_win(tmp_path, monkeypatch):
    import sharp.io_images as io
    from sharp import RegistrationConfig, load_platform

    seen = {}
    monkeypatch.setattr(io, "load_cosmx", _fake_loader(seen))
    cfg = RegistrationConfig(platform="cosmx", cosmx_zarr_dna=tmp_path / "DNA",
                             cosmx_zarr_labels=tmp_path / "labels")
    load_platform(cfg, dna_zarr=tmp_path / "s" / "DNA", labels_zarr=tmp_path / "s" / "labels")
    assert seen["paths"] == (tmp_path / "s" / "DNA", tmp_path / "s" / "labels")


def test_missing_paths_say_what_to_set():
    from sharp import RegistrationConfig, load_platform
    with pytest.raises(ValueError, match="cosmx_zarr_dna"):
        load_platform(RegistrationConfig(platform="cosmx"))

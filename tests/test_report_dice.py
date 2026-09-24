"""Dice can be left out where coverage, not alignment, would set it."""
import numpy as np
import pytest

from sharp import RegistrationConfig, score_alignment


def _pair(seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((128, 128), np.float32)
    a[30:90, 30:90] = 1.0
    b = np.zeros((128, 128), np.float32)
    b[32:92, 31:91] = 1.0                      # slightly offset tissue
    a += rng.random(a.shape).astype(np.float32) * 0.05
    b += rng.random(b.shape).astype(np.float32) * 0.05
    return a, b


def test_dice_is_reported_by_default():
    assert RegistrationConfig().report_dice is True
    s = score_alignment(*_pair())
    assert s.dice is not None and s.iou is not None


def test_turning_it_off_drops_dice_and_iou_only():
    a, b = _pair()
    on, off = score_alignment(a, b), score_alignment(a, b, report_dice=False)
    assert off.dice is None and off.iou is None
    for field in ("nmi", "mutual_information", "edge_correlation", "area_ratio",
                  "overlap_frac", "area_fixed_px", "area_moving_px"):
        assert getattr(off, field) == getattr(on, field), field
    assert off.to_dict()["dice"] is None          # serializes as null, not missing

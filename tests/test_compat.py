"""Small-object and hole removal mean "fewer than N pixels" on every scikit-image."""
import warnings

import numpy as np
from scipy import ndimage as ndi

from sharp._compat import fill_holes_smaller_than, remove_objects_smaller_than


def _bars():
    """Isolated bars of 1..8 pixels."""
    m = np.zeros((5, 80), bool)
    for i, s in enumerate(range(1, 9)):
        m[2, i * 10:i * 10 + s] = True
    return m


def _sizes(mask):
    lab, n = ndi.label(mask)
    return sorted(int((lab == k).sum()) for k in range(1, n + 1))


def test_objects_smaller_than_n_are_removed_and_no_more():
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # no deprecation warnings
        out = remove_objects_smaller_than(_bars(), 3)
        assert out.dtype == bool and _sizes(out) == [3, 4, 5, 6, 7, 8]
        assert _sizes(remove_objects_smaller_than(_bars(), 1)) == list(range(1, 9))


def test_holes_smaller_than_n_are_filled_and_no_more():
    field = ~_bars()                                    # the bars become holes
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _sizes(~fill_holes_smaller_than(field, 3)) == [3, 4, 5, 6, 7, 8]

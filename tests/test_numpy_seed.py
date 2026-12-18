import numpy as np
from numpy.random import default_rng as original_default_rng

from tests.test_doc import stable_random


def test_numpy_helpers_preserve_explicit_zero():
    expected = original_default_rng(0).integers(0, 2**32, size=8)

    for rng in (np.random.default_rng, stable_random):
        np.testing.assert_array_equal(rng(0).integers(0, 2**32, size=8), expected)
        np.testing.assert_array_equal(rng(seed=0).integers(0, 2**32, size=8), expected)

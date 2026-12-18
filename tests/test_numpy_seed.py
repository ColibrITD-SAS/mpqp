from typing import Callable

import numpy as np
import pytest
from numpy.random import Generator
from numpy.random import default_rng as original_default_rng

from tests.test_doc import stable_random


@pytest.fixture(params=["pytest", "doctest"])
def rng_with_fallback(request: pytest.FixtureRequest) -> Callable[..., Generator]:
    if request.param == "doctest":
        return stable_random
    return np.random.default_rng


def test_explicit_zero(rng_with_fallback: Callable[..., Generator]):
    expected = original_default_rng(0).integers(0, 2**32, size=8)
    np.testing.assert_array_equal(
        rng_with_fallback(0).integers(0, 2**32, size=8), expected
    )
    np.testing.assert_array_equal(
        rng_with_fallback(seed=0).integers(0, 2**32, size=8), expected
    )


def test_default_seed(
    rng_with_fallback: Callable[..., Generator], request: pytest.FixtureRequest
):
    omitted = rng_with_fallback().integers(0, 2**32, size=8)
    np.testing.assert_array_equal(
        rng_with_fallback(None).integers(0, 2**32, size=8), omitted
    )
    np.testing.assert_array_equal(
        rng_with_fallback(seed=None).integers(0, 2**32, size=8), omitted
    )

    fixture_seed = (
        351
        if rng_with_fallback is stable_random
        else request.config.getoption("--seed")
    )
    if fixture_seed is not None:
        np.testing.assert_array_equal(
            omitted, original_default_rng(fixture_seed).integers(0, 2**32, size=8)
        )


def test_numpy_seed_inputs(rng_with_fallback: Callable[..., Generator]):
    for seed in (np.array([1, 2]), np.random.SeedSequence(21)):
        np.testing.assert_array_equal(
            rng_with_fallback(seed=seed).integers(0, 2**32, size=8),
            original_default_rng(seed).integers(0, 2**32, size=8),
        )

    bit_generator = np.random.PCG64(21)
    assert rng_with_fallback(bit_generator).bit_generator is bit_generator
    generator = original_default_rng(21)
    assert rng_with_fallback(generator) is generator


def test_rejects_duplicate_seed(rng_with_fallback: Callable[..., Generator]):
    with pytest.raises(TypeError):
        rng_with_fallback(1, seed=2)

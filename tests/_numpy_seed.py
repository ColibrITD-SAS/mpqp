from typing import Any, Callable

from numpy.random import Generator, default_rng


def rng_with_fallback(fallback_seed: int) -> Callable[..., Generator]:
    """Use the fixture seed only when a caller omits a seed or passes None."""

    def stable_random(seed: Any = None) -> Generator:
        return default_rng(fallback_seed if seed is None else seed)

    return stable_random

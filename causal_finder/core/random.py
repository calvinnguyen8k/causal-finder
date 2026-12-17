# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Random state handling. The global NumPy random state is never used."""

from __future__ import annotations

import numpy as np

RandomState = int | np.random.Generator | np.random.SeedSequence | None


def check_random_state(random_state: RandomState) -> np.random.Generator:
    """Return a ``numpy.random.Generator`` for an int, a generator, a seed sequence or None.

    A generator passed in is returned as is (not copied), so draws advance it.
    """
    if isinstance(random_state, np.random.Generator):
        return random_state
    if random_state is None or isinstance(random_state, int | np.integer | np.random.SeedSequence):
        return np.random.default_rng(random_state)
    raise TypeError(
        f"random_state must be an int, a numpy Generator, a SeedSequence or None, not {type(random_state).__name__}"
    )


def spawn(rng: np.random.Generator, n: int) -> list[np.random.Generator]:
    """Independent child generators, for parallel or repeated work."""
    return [np.random.default_rng(s) for s in rng.bit_generator.seed_seq.spawn(n)]

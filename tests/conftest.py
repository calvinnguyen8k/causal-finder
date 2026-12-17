import os

# One OpenMP thread per test process: pytest-xdist already runs one process per core, and
# scikit-learn's histogram gradient boosting with several threads per process oversubscribes the
# CPUs (15x slower in our CI-sized containers). Must be set before scikit-learn starts OpenMP.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(20261217)

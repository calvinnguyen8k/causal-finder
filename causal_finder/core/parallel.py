# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Execution backends for independent tasks: cross-fitting folds, bootstrap and refutation refits, replicates.

Every loop of independent fits in the library goes through
:func:`parallel_map`. Which backend runs it is chosen once, by the caller:

.. code-block:: python

    with cf.parallel_backend("joblib", n_jobs=4):
        res = cf.estimation.AIPW().fit(data).estimate()

    with cf.parallel_backend("spark"):  # the active SparkSession, or a local one
        study = cf.validate.coverage_study(...)

Results do not depend on the backend. Every random draw a task needs is
made before the tasks are handed out, in the same order as a sequential
run, so ``sequential``, ``joblib`` and ``spark`` give the same numbers for
the same seeds (up to floating point in the models themselves).

Tasks started by a backend run their own inner loops sequentially, so
nested parallelism never oversubscribes the machine.
"""

from __future__ import annotations

import contextlib
import contextvars
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

__all__ = [
    "Backend",
    "SequentialBackend",
    "JoblibBackend",
    "SparkBackend",
    "get_backend",
    "set_backend",
    "parallel_backend",
    "parallel_map",
]


class Backend:
    """Runs ``fn`` on every item and returns the results in the order of the items."""

    name = "backend"

    def map(self, fn: Callable[[Any], Any], items: Sequence[Any]) -> list[Any]:  # pragma: no cover - abstract
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class SequentialBackend(Backend):
    """A plain loop in this process (the default)."""

    name = "sequential"

    def map(self, fn, items):
        return [fn(x) for x in items]


class JoblibBackend(Backend):
    """Processes (or threads) on this machine through joblib, which ships with scikit-learn.

    Parameters
    ----------
    n_jobs : int
        Workers; -1 uses every core.
    prefer : "processes" or "threads"
        Threads avoid copying the data and suit models that release the GIL
        (most scikit-learn tree ensembles and linear algebra).
    """

    name = "joblib"

    def __init__(self, n_jobs: int = -1, prefer: str = "processes") -> None:
        if prefer not in ("processes", "threads"):
            raise ValueError("prefer is 'processes' or 'threads'")
        if n_jobs == 0:
            raise ValueError("n_jobs cannot be 0")
        self.n_jobs = int(n_jobs)
        self.prefer = prefer

    def map(self, fn, items):
        items = list(items)
        if len(items) <= 1 or self.n_jobs == 1:
            return [fn(x) for x in items]
        from joblib import Parallel, delayed

        return list(Parallel(n_jobs=self.n_jobs, prefer=self.prefer)(delayed(_run_inner)(fn, x) for x in items))

    def __repr__(self) -> str:
        return f"JoblibBackend(n_jobs={self.n_jobs}, prefer={self.prefer!r})"


class SparkBackend(Backend):
    """Tasks on a Spark cluster, one task per item (needs the ``spark`` extra: pyspark).

    The function and the items are broadcast once to the executors, and each
    task runs one item. Use it for work that is heavy per item (refits on a
    large sample, benchmark replicates); for light tasks the scheduling cost
    dominates.

    Parameters
    ----------
    spark : SparkSession, optional
        Defaults to the active session, or a new local one.
    num_slices : int, optional
        Spark partitions; defaults to one per item.
    """

    name = "spark"

    def __init__(self, spark=None, num_slices: int | None = None) -> None:
        self.spark = spark
        self.num_slices = num_slices

    def _session(self):
        if self.spark is not None:
            return self.spark
        try:
            from pyspark.sql import SparkSession
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError("the spark backend needs pyspark: pip install 'causal-finder[spark]'") from e
        return SparkSession.getActiveSession() or SparkSession.builder.getOrCreate()

    def map(self, fn, items):
        items = list(items)
        if not items:
            return []
        from pyspark import cloudpickle  # functions defined inside functions, lambdas included

        sc = self._session().sparkContext
        payload = sc.broadcast(cloudpickle.dumps((fn, items)))
        token = uuid.uuid4().hex
        try:
            slices = self.num_slices or len(items)
            rdd = sc.parallelize(range(len(items)), slices)
            out = rdd.map(lambda i: (i, _run_broadcast(payload, token, i))).collect()
        finally:
            payload.unpersist()
        return [r for _, r in sorted(out, key=lambda kv: kv[0])]

    def __repr__(self) -> str:
        return f"SparkBackend(num_slices={self.num_slices})"


_BACKENDS: dict[str, type[Backend]] = {
    "sequential": SequentialBackend,
    "joblib": JoblibBackend,
    "spark": SparkBackend,
}
_SEQUENTIAL = SequentialBackend()
_current: contextvars.ContextVar[Backend | None] = contextvars.ContextVar("causal_finder_backend", default=None)


def _make(backend: str | Backend | None, **kwargs) -> Backend:
    if backend is None:
        return SequentialBackend()
    if isinstance(backend, Backend):
        if kwargs:
            raise TypeError("options go to the backend's constructor, not with a backend instance")
        return backend
    if backend not in _BACKENDS:
        raise ValueError(f"backend is one of {sorted(_BACKENDS)} or a Backend instance, not {backend!r}")
    return _BACKENDS[backend](**kwargs)


def _run_inner(fn, x):
    """Run one task with sequential inner loops (no nested parallelism)."""
    token = _current.set(_SEQUENTIAL)
    try:
        return fn(x)
    finally:
        _current.reset(token)


_UNPICKLED: dict[int, Any] = {}


def _run_broadcast(payload, token: str, i: int):
    """Run item ``i`` of a broadcast ``(fn, items)``, unpickled once per Python worker."""
    import pickle

    if token not in _UNPICKLED:
        _UNPICKLED.clear()  # keep only the current job's payload
        _UNPICKLED[token] = pickle.loads(payload.value)
    fn, items = _UNPICKLED[token]
    return _run_inner(fn, items[i])


def get_backend() -> Backend:
    """The backend that :func:`parallel_map` uses here."""
    return _current.get() or _SEQUENTIAL


def set_backend(backend: str | Backend | None, **kwargs) -> Backend:
    """Set the backend for this thread or task until changed; returns the previous one."""
    previous = get_backend()
    _current.set(_make(backend, **kwargs))
    return previous


@contextlib.contextmanager
def parallel_backend(backend: str | Backend | None, **kwargs) -> Iterator[Backend]:
    """Use ``backend`` inside a ``with`` block: ``"sequential"``, ``"joblib"`` (``n_jobs``, ``prefer``),
    ``"spark"`` (``spark``, ``num_slices``) or a :class:`Backend` instance."""
    b = _make(backend, **kwargs)
    token = _current.set(b)
    try:
        yield b
    finally:
        _current.reset(token)


def parallel_map(fn: Callable[[Any], Any], items: Iterable[Any], backend: str | Backend | None = None) -> list[Any]:
    """``[fn(x) for x in items]`` on the current backend (or ``backend``), results in item order.

    ``fn`` must be deterministic given its item: draw any random numbers
    before calling this and pass them in the items.
    """
    b = get_backend() if backend is None else _make(backend)
    return b.map(fn, list(items))

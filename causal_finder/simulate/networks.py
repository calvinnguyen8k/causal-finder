# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Random networks for interference worlds: undirected, unweighted, no self-loops.

Every generator returns a symmetric 0/1 ``scipy.sparse.csr_matrix``.
causalsim's audit found "random" and "small-world" agent networks built as
directed graphs (Erdos-Renyi and Watts-Strogatz graphs are undirected) and a
grid that only worked for square numbers of agents; here symmetry is checked
on every output (:func:`check_undirected`) and the grid takes any ``n``.

- :func:`erdos_renyi`: each pair linked with probability ``p``.
- :func:`watts_strogatz`: ring lattice of ``k`` neighbours, each edge rewired with probability ``p``.
- :func:`barabasi_albert`: preferential attachment, ``m`` links per new node.
- :func:`grid`: a 4-neighbour lattice of any size (last row partly filled).
- :func:`stochastic_block`: communities with dense links inside and sparse between;
  also returns the community of every node (clusters for cluster designs).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import sparse

from ..core.random import RandomState, check_random_state

__all__ = [
    "erdos_renyi",
    "watts_strogatz",
    "barabasi_albert",
    "grid",
    "stochastic_block",
    "check_undirected",
    "degrees",
]


def _from_edges(n: int, i: np.ndarray, j: np.ndarray) -> sparse.csr_matrix:
    i, j = np.asarray(i, dtype=np.int64), np.asarray(j, dtype=np.int64)
    keep = i != j
    i, j = i[keep], j[keep]
    a = sparse.coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    a.data[:] = 1.0  # duplicate edges collapse to one
    a.eliminate_zeros()
    return check_undirected(a.astype(np.int8))


def check_undirected(adjacency) -> sparse.csr_matrix:
    """Return ``adjacency`` as CSR after checking it is square, symmetric, 0/1 and loop-free."""
    a = sparse.csr_matrix(adjacency)
    if a.shape[0] != a.shape[1]:
        raise ValueError("adjacency must be square")
    if a.diagonal().any():
        raise ValueError("adjacency has self-loops")
    if (a != a.T).nnz:
        raise ValueError("adjacency is not symmetric: interference networks here are undirected")
    if a.nnz and not np.all(a.data == 1):
        raise ValueError("adjacency must be 0/1")
    return a


def degrees(adjacency) -> np.ndarray:
    """The number of links of each unit."""
    return np.asarray(sparse.csr_matrix(adjacency).sum(axis=1)).ravel().astype(np.int64)


def erdos_renyi(n: int, p: float | None = None, mean_degree: float | None = None, random_state: RandomState = None):
    """G(n, p): each of the ``n(n-1)/2`` pairs is linked independently (give ``p`` or ``mean_degree``)."""
    if (p is None) == (mean_degree is None):
        raise ValueError("give p or mean_degree")
    if p is None:
        p = mean_degree / max(n - 1, 1)
    if not 0 <= p <= 1:
        raise ValueError("p is a probability")
    rng = check_random_state(random_state)
    m = rng.binomial(n * (n - 1) // 2, p)
    # sample m distinct pairs i < j by rejection on random pairs (fast for sparse graphs)
    pairs: set = set()
    while len(pairs) < m:
        k = m - len(pairs)
        a = rng.integers(0, n, 2 * k + 16)
        b = rng.integers(0, n, 2 * k + 16)
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        for x, y in zip(lo[lo != hi], hi[lo != hi], strict=True):
            pairs.add((int(x), int(y)))
            if len(pairs) == m:
                break
    e = np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)
    return _from_edges(n, e[:, 0], e[:, 1])


def watts_strogatz(n: int, k: int = 4, p: float = 0.1, random_state: RandomState = None):
    """Ring lattice where each node links to its ``k`` nearest neighbours (``k`` even), then rewiring.

    Each lattice edge ``(i, i + j)`` is rewired with probability ``p`` to
    ``(i, w)`` with ``w`` uniform among nodes not already linked to ``i``
    (the Watts-Strogatz construction, as in networkx).
    """
    if k % 2 or k < 2 or k >= n:
        raise ValueError("k is an even number with 2 <= k < n")
    rng = check_random_state(random_state)
    nbrs = [set() for _ in range(n)]
    for j in range(1, k // 2 + 1):
        for i in range(n):
            a, b = i, (i + j) % n
            nbrs[a].add(b)
            nbrs[b].add(a)
    for j in range(1, k // 2 + 1):
        for i in range(n):
            b = (i + j) % n
            if b in nbrs[i] and rng.random() < p:
                choices = n - 1 - len(nbrs[i])
                if choices <= 0:
                    continue
                w = int(rng.integers(0, n))
                while w == i or w in nbrs[i]:
                    w = int(rng.integers(0, n))
                nbrs[i].discard(b)
                nbrs[b].discard(i)
                nbrs[i].add(w)
                nbrs[w].add(i)
    rows = np.repeat(np.arange(n), [len(s) for s in nbrs])
    cols = np.fromiter((c for s in nbrs for c in sorted(s)), dtype=np.int64, count=len(rows))
    return _from_edges(n, rows, cols)


def barabasi_albert(n: int, m: int = 2, random_state: RandomState = None):
    """Preferential attachment: start from ``m`` nodes, each new node links to ``m`` existing ones
    chosen with probability proportional to degree (repeated-nodes list, as in networkx)."""
    if m < 1 or m >= n:
        raise ValueError("m is a positive integer below n")
    rng = check_random_state(random_state)
    targets = list(range(m))
    repeated: list[int] = []
    src, dst = [], []
    for v in range(m, n):
        for t in targets:
            src.append(v)
            dst.append(t)
        repeated.extend(targets)
        repeated.extend([v] * m)
        chosen: set = set()
        while len(chosen) < m:
            chosen.add(repeated[int(rng.integers(0, len(repeated)))])
        targets = list(chosen)
    return _from_edges(n, np.array(src), np.array(dst))


def grid(n: int, width: int | None = None):
    """A 4-neighbour lattice with ``n`` nodes laid out row by row (``width`` defaults to ceil(sqrt(n)))."""
    if n < 1:
        raise ValueError("n must be positive")
    w = int(width) if width is not None else int(np.ceil(np.sqrt(n)))
    if w < 1:
        raise ValueError("width must be positive")
    idx = np.arange(n)
    right = idx[(idx % w < w - 1) & (idx + 1 < n)]
    down = idx[idx + w < n]
    return _from_edges(n, np.r_[right, down], np.r_[right + 1, down + w])


def stochastic_block(
    sizes: Sequence[int], p_in: float, p_out: float, random_state: RandomState = None
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Communities of the given ``sizes``: pairs within a community link with ``p_in``, across with ``p_out``.

    Returns ``(adjacency, community)`` with ``community[i]`` the block of node ``i``.
    """
    if not (0 <= p_in <= 1 and 0 <= p_out <= 1):
        raise ValueError("p_in and p_out are probabilities")
    rng = check_random_state(random_state)
    sizes = [int(s) for s in sizes]
    n = sum(sizes)
    community = np.repeat(np.arange(len(sizes)), sizes)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    src, dst = [], []
    for a, (sa, na) in enumerate(zip(starts, sizes, strict=True)):
        for b in range(a, len(sizes)):
            sb, nb = starts[b], sizes[b]
            p = p_in if a == b else p_out
            if p == 0 or na == 0 or nb == 0:
                continue
            block = rng.random((na, nb)) < p
            if a == b:
                block = np.triu(block, 1)
            i, j = np.nonzero(block)
            src.append(i + sa)
            dst.append(j + sb)
    if not src:
        return sparse.csr_matrix((n, n), dtype=np.int8), community
    return _from_edges(n, np.concatenate(src), np.concatenate(dst)), community

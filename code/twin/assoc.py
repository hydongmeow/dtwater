"""
assoc.py
========
Type-aware association between process channels, fitted on CLEAN NORMAL data.

Why not just Pearson
--------------------
A water-treatment historian is a mixed-type table.  Of SWaT's 45 retained
channels 21 are discrete (valve / pump status, 2–4 states); of WADI's 93, 33
are.  Pearson's r on a 0/1 column is defined but its magnitude is bounded by the
class balance, so a valve that is open 97 % of the time can never score above
~0.17 against anything, no matter how deterministic the coupling.  Running one
Pearson call over the whole table therefore systematically erases exactly the
actuator↔flow edges a process graph most needs.

Three statistics, one per pair type:

    continuous × continuous   |Pearson r|
    continuous × discrete     |point-biserial r|   (mean shift / pooled sd)
    discrete   × discrete     Cramér's V           (χ² based, in [0, 1])

All three land in [0, 1] and all three are 0 for independence, so the blocks are
commensurable and can be assembled into one affinity matrix.

Everything in this module is computed on clean normal rows only.  It feeds the
topology identification (``topo_ident``), the base graph (``graph.build_base_graph``)
and nothing that ever sees a label.
"""
from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np


def infer_node_types(X: np.ndarray, feature_names: Sequence[str],
                     discrete_max_unique: int = 6) -> np.ndarray:
    """0 = continuous sensor, 1 = discrete actuator / status.

    Inferred from cardinality rather than from a name prefix: status tags are
    spelled ``MV101`` on one plant and ``1_MV_002_STATUS`` on another, and no
    ``startswith`` test survives both.  Cardinality does.
    """
    types = np.zeros(len(feature_names), dtype=np.int64)
    for i in range(X.shape[1]):
        col = X[:, i]
        col = col[np.isfinite(col)]
        if col.size and np.unique(col).size <= discrete_max_unique:
            types[i] = 1
    return types


def _safe_std(a: np.ndarray) -> np.ndarray:
    s = a.std(axis=0)
    s[s < 1e-8] = np.nan                  # constant channel → association undefined
    return s


def pearson_block(Xc: np.ndarray) -> np.ndarray:
    """|Pearson r| among continuous channels; NaN where a channel is constant.

    The divisor is ``n``, matching the population standard deviation used to
    whiten the columns.  Dividing by ``n-1`` against a ddof=0 std leaves a
    systematic factor of n/(n-1) on every correlation — harmless at n = 200 000
    but enough to put the diagonal above 1 and to make the block inconsistent
    with the other two association statistics, which are bounded by construction.
    """
    if Xc.shape[1] == 0:
        return np.zeros((0, 0))
    Z = (Xc - Xc.mean(0)) / _safe_std(Xc)
    return np.abs((Z.T @ Z) / max(Xc.shape[0], 1))


def point_biserial_block(Xc: np.ndarray, Xd: np.ndarray) -> np.ndarray:
    """|point-biserial r| between each continuous and each discrete channel.

    r_pb = (m₁ − m₀)/s · √(p(1−p)) with the discrete channel split at its median.
    Written out rather than delegated to Pearson so that multi-state status tags
    ({0, 1, 2}) are dichotomised explicitly instead of being silently treated as
    an interval scale.
    """
    nc, nd = Xc.shape[1], Xd.shape[1]
    if nc == 0 or nd == 0:
        return np.zeros((nc, nd))
    out = np.zeros((nc, nd))
    cs = _safe_std(Xc)
    for j in range(nd):
        col = Xd[:, j]
        g = col > np.median(col)
        if g.all() or (~g).all():
            continue
        p = g.mean()
        out[:, j] = np.abs((Xc[g].mean(0) - Xc[~g].mean(0)) / cs * np.sqrt(p * (1 - p)))
    return out


def cramers_v_block(Xd: np.ndarray, max_states: int = 8) -> np.ndarray:
    """Cramér's V between discrete channels."""
    nd = Xd.shape[1]
    if nd == 0:
        return np.zeros((0, 0))
    n = Xd.shape[0]
    codes, cards = [], []
    for j in range(nd):
        u, c = np.unique(Xd[:, j], return_inverse=True)
        if u.size > max_states:                     # too many states → treat as noise
            c, u = np.zeros(n, dtype=np.int64), np.array([0.0])
        codes.append(c)
        cards.append(u.size)
    V = np.zeros((nd, nd))
    for i in range(nd):
        for j in range(i + 1, nd):
            ki, kj = cards[i], cards[j]
            if ki < 2 or kj < 2:
                continue
            obs = np.zeros((ki, kj))
            np.add.at(obs, (codes[i], codes[j]), 1.0)
            exp = obs.sum(1, keepdims=True) @ obs.sum(0, keepdims=True) / n
            exp[exp < 1e-12] = 1e-12
            chi2 = ((obs - exp) ** 2 / exp).sum()
            v = np.sqrt((chi2 / n) / max(min(ki, kj) - 1, 1))
            V[i, j] = V[j, i] = min(v, 1.0)
    return V


def association_matrix(X_normal: np.ndarray, node_types: np.ndarray,
                       threshold: float = 0.0, max_rows: int = 300_000) -> np.ndarray:
    """(d, d) symmetric type-aware affinity in [0, 1], zero diagonal.

    ``threshold`` zeroes associations weaker than it — noise at |r| ≈ 0.05 on a
    100 k-row sample is not evidence of coupling, and leaving it in makes every
    node adjacent to every other one.
    """
    X = np.asarray(X_normal, dtype=np.float64)
    X = X[np.isfinite(X).all(axis=1)]
    if len(X) > max_rows:
        X = X[:: int(np.ceil(len(X) / max_rows))]
    d = X.shape[1]
    if X.shape[0] < 10:
        warnings.warn("fewer than 10 clean rows; the association matrix is unreliable")
        return np.zeros((d, d))

    cont = np.where(node_types == 0)[0]
    disc = np.where(node_types == 1)[0]
    A = np.zeros((d, d))
    cd = point_biserial_block(X[:, cont], X[:, disc])
    A[np.ix_(cont, cont)] = pearson_block(X[:, cont])
    A[np.ix_(cont, disc)] = cd
    A[np.ix_(disc, cont)] = cd.T
    A[np.ix_(disc, disc)] = cramers_v_block(X[:, disc])

    A = np.clip(np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
    np.fill_diagonal(A, 0.0)
    if threshold > 0:
        A[A < threshold] = 0.0
    return 0.5 * (A + A.T)


def lagged_association(X_normal: np.ndarray, node_types: np.ndarray,
                       max_lag: int = 30, lag_stride: int = 3,
                       max_rows: int = 200_000, threshold: float = 0.0) -> np.ndarray:
    """max over lag ℓ ∈ [0, ``max_lag``] of the type-aware association at that lag.

    A treatment train has real transport delay: a pump change upstream moves a
    downstream flow some seconds later, and the instantaneous statistic scores
    that pair near zero.  Taking the max over lags recovers the single most
    physically meaningful class of edge that a zero-lag matrix always misses, at
    the cost of being undirected (max over both orderings is kept).
    """
    X = np.asarray(X_normal, dtype=np.float64)
    X = X[np.isfinite(X).all(axis=1)]
    if len(X) > max_rows:
        X = X[:: int(np.ceil(len(X) / max_rows))]
    best = association_matrix(X, node_types, threshold=0.0, max_rows=max_rows)
    for L in range(max(1, lag_stride), max_lag + 1, max(1, lag_stride)):
        if len(X) - L < 100:
            break
        stacked = np.concatenate([X[:-L], X[L:]], axis=1)
        tt = np.concatenate([node_types, node_types])
        M = association_matrix(stacked, tt, threshold=0.0, max_rows=max_rows)
        d = X.shape[1]
        cross = M[:d, d:]                            # rows lead columns by L
        best = np.maximum(best, np.maximum(cross, cross.T))
    np.fill_diagonal(best, 0.0)
    if threshold > 0:
        best[best < threshold] = 0.0
    return 0.5 * (best + best.T)


def partial_association(X_normal: np.ndarray, shrinkage: float = 0.05,
                        max_rows: int = 300_000) -> np.ndarray:
    """|partial correlation| from the shrunk precision matrix.

    Marginal association cannot tell a direct coupling from a chain: if A drives
    B drives C then corr(A, C) is large and a marginal graph invents an A–C edge
    that no pipe realises.  Conditioning on every other channel removes exactly
    that.  Partial correlations are numerically smaller than marginal ones, so a
    lower threshold is appropriate downstream.
    """
    X = np.asarray(X_normal, dtype=np.float64)
    X = X[np.isfinite(X).all(axis=1)]
    if len(X) > max_rows:
        X = X[:: int(np.ceil(len(X) / max_rows))]
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd < 1e-8, 1.0, sd)
    Z[:, sd < 1e-8] = 0.0
    d = Z.shape[1]
    R = (1.0 - shrinkage) * (Z.T @ Z / len(Z)) + shrinkage * np.eye(d)
    P = np.linalg.pinv(R)
    dg = np.sqrt(np.clip(np.diag(P), 1e-12, None))
    PC = np.abs(-P / np.outer(dg, dg))
    np.fill_diagonal(PC, 0.0)
    return np.clip(0.5 * (PC + PC.T), 0.0, 1.0)

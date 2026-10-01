"""
topo_ident.py
=============
Plant-agnostic *process topology identification* (§IV-1).

The problem
-----------
Every graph-based ICS detector needs to know which sensors belong to the same
process unit and which units are adjacent along the material flow.  The usual
answer is a hand-written table (``SWAT_INTER_PROCESS_EDGES``) or a plant-specific
regex (``^([A-Z]+)(\\d)(\\d{2})$``).  Both are wrong for the next plant, and both
make "our method generalises" an unverifiable claim.

This module derives the same structure from two things every historian already
has: the **tag list** and a window of **clean normal data**.  Nothing here names
SWaT or WADI; the published tag schemas are used only as an optional *scoring
reference* (``agreement_with``) so the induced partition can be checked against
documented ground truth when it happens to exist.

The method, in three stages
---------------------------
1. ``induce_tag_fields``  — **tag-schema induction**.  An instrument tag is a
   structured identifier: alternating alphabetic runs (instrument class, e.g.
   ``FIT``, ``AIT``, ``MV``) and numeric runs (area / loop / instance).  Each tag
   is tokenised into those runs and a family of candidate *field extractors* is
   enumerated — "the first numeric run", "the first character of the first
   numeric run", "the first numeric run followed by the first alphabetic run",
   and the right-anchored mirrors of each.  Every extractor induces a candidate
   partition of the tag set.  No extractor is privileged a priori.

2. ``score_partition`` — **data-driven validation**.  A candidate partition is
   only a process decomposition if sensors inside a group really are more
   strongly coupled than sensors across groups.  Each partition is therefore
   scored by its *weighted modularity* on the type-aware association matrix
   (``assoc.association_matrix``) built on clean normal data, times its coverage
   of the tag list, times a **type-mixing** factor that penalises a field for
   merely reproducing the continuous/discrete split (see ``score_partition`` —
   that is how induction latches onto the instrument-class field instead of the
   area field).  The winner is admitted only if its modularity survives a
   **permutation test** against random relabellings of the same shape
   (``modularity_z`` ≥ ``SYMBOLIC_MIN_Z``).

3. ``detect_communities`` — **fallback**.  If no tag field passes the
   permutation test — free-text names, vendor point ids — greedy modularity
   community detection on the same association matrix supplies the grouping,
   with undersized communities re-attached by ``merge_singletons``.  It is
   deliberately *not* used as a competitor to be beaten: communities are fitted
   to maximise modularity, so a fixed partition cannot win a comparison on that
   objective, and losing it would say nothing about whether the tag field
   carries process structure.

Flow ordering and unit adjacency
--------------------------------
Grouping alone does not say which units are *adjacent*.  ``order_units`` recovers
a one-dimensional **flow coordinate**: for every cross-unit *channel* pair whose
association is strong enough, the sign of the lag that maximises their
cross-correlation votes on which unit is upstream, weighted by that correlation.
Votes are taken between channels rather than between unit-mean signals because a
unit's sensors partly cancel in the mean — a tank's level rises exactly as its
outflow falls — which measurably destroys the lead evidence.

Transport delay is a physical fact, so this measures the plant rather than
fitting noise.  Units whose every comparison is a coin flip (max |vote| below
``ORDER_MIN_VOTE``) are reported as unordered rather than pinned to an arbitrary
position.

A linear coordinate cannot represent a recycle path — backwash and CIP return
from the last stage to the middle of the plant — so ``unit_adj`` additionally
keeps unit pairs that are MUTUALLY among each other's ``top_transport`` most
strongly coupled partners (``mutual_top_links``), and ``inter_mask`` is the union
of rank adjacency and that evidence.  On SWaT this recovers the documented
P6 → P3 backwash return, which no flow coordinate could place.

Output
------
``identify_topology`` returns a :class:`ProcessTopology` carrying the node types,
the unit assignment, the flow coordinate, the identified unit adjacency, the
provenance of every decision and a human-readable report.  It is a drop-in for
the hand-written topology used by ``twin.graph`` — the learner, the masks and the
XAI layer consume it unchanged.

Validated on both benchmark plants (``scripts/identify_topology.py``): the
induced partition recovers the documented SWaT stage assignment exactly
(ARI = 1.00) and the WADI one at ARI = 0.75, where the disagreement is that the
induced partition is *finer* — it separates the 2A and 2B sub-areas that the
published regex collapses into one.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .assoc import association_matrix, infer_node_types

# A candidate partition is rejected outright outside these bounds.  Fewer than 2
# groups is no decomposition at all; more than d/3 leaves ~2 sensors per unit,
# at which point "intra-process" carries no information.
MIN_UNITS = 2
MAX_UNIT_FRACTION = 1.0 / 3.0

# A unit pair must win at least this share of its lead-lag votes before the
# ordering claims a direction.
ORDER_MIN_VOTE = 0.15

_RUN = re.compile(r"[A-Za-z]+|[0-9]+")
_SEP = re.compile(r"[^A-Za-z0-9]+")

# How many standard deviations above a degree-preserving random relabelling a
# symbolic partition's modularity must sit before the tag field is believed.
# This, not a comparison against community detection, is the admission test:
# communities are *fitted* to maximise modularity, so comparing a fixed
# partition against them on that objective is a contest the fixed one cannot
# win, and losing it says nothing about whether the tag field carries process
# structure.  A permutation null answers the question actually being asked —
# "does this field explain the couplings better than chance?" — and z > 3 is a
# conventional, plant-independent bar.
SYMBOLIC_MIN_Z = 3.0

# A "unit" of one sensor is not a process unit.  Singletons produced by
# community detection are re-attached to the community they associate with most
# strongly, or dropped to unit 0 (plant-wide) when they associate with nothing.
MIN_UNIT_SIZE = 2


# ──────────────────────────────────────────────────────────────────────────────
# 1. TAG-SCHEMA INDUCTION
# ──────────────────────────────────────────────────────────────────────────────

def tokenize_tag(name: str) -> Tuple[List[str], List[str]]:
    """``'2B_AIT_002_PV'`` → (alpha runs ``['B','AIT','PV']``, digit runs ``['2','002']``).

    Character-class runs, ignoring separators: an unseparated tag (``FIT101``)
    and a separated one (``1_FIT_101``) decompose the same way, so the same
    extractor family reaches both conventions.
    """
    alpha: List[str] = []
    digit: List[str] = []
    for tok in _RUN.findall(str(name).strip().upper()):
        (digit if tok[0].isdigit() else alpha).append(tok)
    return alpha, digit


def segment_tag(name: str) -> List[str]:
    """``'2B_AIT_002_PV'`` → ``['2B', 'AIT', '002', 'PV']`` — separator-delimited fields.

    Complementary to :func:`tokenize_tag`, not redundant with it.  A plant that
    separates its area code writes it as one field even when the code mixes
    letters and digits (``2A``, ``2B``, ``P1``), and character-class runs split
    exactly that field in two.  Reading the delimiter recovers it whole.
    """
    return [s for s in _SEP.split(str(name).strip().upper()) if s]


def _run_at(runs: Sequence[str], i: int) -> Optional[str]:
    """``runs[i]`` for i >= 0, ``runs[i]`` from the right for i < 0; None if absent."""
    if i >= 0:
        return runs[i] if i < len(runs) else None
    return runs[i] if -i <= len(runs) else None


@dataclass(frozen=True)
class TagField:
    """One candidate way of reading a unit identifier out of a tag."""

    name: str
    fn: Callable[[str], Optional[str]]

    def apply(self, names: Sequence[str]) -> List[Optional[str]]:
        return [self.fn(n) for n in names]


def induce_tag_fields(max_runs: int = 3, max_prefix: int = 2) -> List[TagField]:
    """Enumerate candidate field extractors — the hypothesis space of tag schemas.

    Covers, without naming any plant:
      * the i-th alphabetic / numeric run, left- and right-anchored;
      * a length-``p`` prefix of a numeric run (an area digit inside a loop
        number, e.g. the leading ``1`` of ``101``);
      * a numeric run concatenated with the alphabetic run that follows it (a
        lettered sub-area such as ``2B``);
      * an alphabetic run concatenated with the leading digits of the numeric run
        that follows it (an instrument-class-qualified area).
    """
    fields: List[TagField] = []

    def add(label: str, fn: Callable[[str], Optional[str]]):
        fields.append(TagField(label, fn))

    for i in list(range(max_runs)) + [-1]:
        add(f"alpha[{i}]", lambda n, i=i: _run_at(tokenize_tag(n)[0], i))
        add(f"digit[{i}]", lambda n, i=i: _run_at(tokenize_tag(n)[1], i))
        for p in range(1, max_prefix + 1):
            def _pref(n, i=i, p=p):
                v = _run_at(tokenize_tag(n)[1], i)
                return v[:p] if v else None
            add(f"digit[{i}][:{p}]", _pref)

    for i in range(max_runs):
        for p in range(1, max_prefix + 1):
            def _da(n, i=i, p=p):
                a, dg = tokenize_tag(n)
                v = _run_at(dg, i)
                w = _run_at(a, i)
                return (v[:p] + w) if (v and w) else None
            add(f"digit[{i}][:{p}]+alpha[{i}]", _da)

            def _ad(n, i=i, p=p):
                a, dg = tokenize_tag(n)
                w = _run_at(a, i)
                v = _run_at(dg, i)
                return (w + v[:p]) if (v and w) else None
            add(f"alpha[{i}]+digit[{i}][:{p}]", _ad)

    # separator-delimited fields, whole and prefixed
    for i in list(range(max_runs)) + [-1]:
        add(f"seg[{i}]", lambda n, i=i: _run_at(segment_tag(n), i))
        for p in range(1, max_prefix + 1):
            def _sp(n, i=i, p=p):
                v = _run_at(segment_tag(n), i)
                return v[:p] if v else None
            add(f"seg[{i}][:{p}]", _sp)

    return fields


# ──────────────────────────────────────────────────────────────────────────────
# 2. PARTITION SCORING
# ──────────────────────────────────────────────────────────────────────────────

def labels_from_values(values: Sequence[Optional[str]]) -> Tuple[np.ndarray, List[str]]:
    """Map extracted field values to contiguous ints.  ``None`` → label 0 = unassigned."""
    uniq = sorted({v for v in values if v is not None})
    lut = {v: i + 1 for i, v in enumerate(uniq)}
    ids = np.array([lut.get(v, 0) for v in values], dtype=np.int64)
    return ids, ["<unassigned>"] + uniq


def modularity(A: np.ndarray, labels: np.ndarray) -> float:
    """Newman–Girvan weighted modularity of ``labels`` on affinity ``A``.

    Q = (1/2m) Σ_ij [A_ij − k_i k_j / 2m] δ(c_i, c_j),  A symmetric, zero diagonal.
    Returns 0.0 for a degenerate graph so callers never divide by an empty sum.
    """
    A = np.asarray(A, dtype=np.float64)
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    k = A.sum(axis=1)
    two_m = k.sum()
    if two_m <= 1e-12:
        return 0.0
    same = labels[:, None] == labels[None, :]
    return float(((A - np.outer(k, k) / two_m) * same).sum() / two_m)


def _nmi(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised mutual information between two labellings, without sklearn."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return 0.0
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    if len(ua) < 2 or len(ub) < 2:
        return 0.0
    joint = np.zeros((len(ua), len(ub)))
    np.add.at(joint, (ia, ib), 1.0)
    joint /= n
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(joint * np.log(joint / (pa @ pb)))
        ha = -float((pa * np.log(pa)).sum())
        hb = -float((pb * np.log(pb)).sum())
    den = np.sqrt(max(ha, 1e-12) * max(hb, 1e-12))
    return float(np.clip(mi / den, 0.0, 1.0))


def modularity_z(A: np.ndarray, labels: np.ndarray, n_perm: int = 200,
                 seed: int = 0) -> float:
    """How many σ above a random relabelling this partition's modularity sits.

    The null keeps the group-size profile exactly and shuffles which node goes
    where, so the comparison isolates "do these particular sensors belong
    together?" from "is a partition of this shape good on this graph?".  Returns
    +inf when the null has no spread (a degenerate graph).
    """
    q = modularity(A, labels)
    rng = np.random.default_rng(seed)
    perm = np.array([modularity(A, rng.permutation(labels)) for _ in range(n_perm)])
    sd = float(perm.std())
    if sd < 1e-12:
        return float("inf") if q > float(perm.mean()) + 1e-12 else 0.0
    return float((q - perm.mean()) / sd)


def merge_singletons(A: np.ndarray, labels: np.ndarray,
                     min_size: int = MIN_UNIT_SIZE) -> np.ndarray:
    """Re-attach undersized communities to their best-associated neighbour.

    Greedy modularity happily peels a weakly-connected sensor off into its own
    community, which raises Q and produces something that is not a process unit:
    a one-node "stage" has an empty intra-unit mask and turns the flow ordering
    into a tournament over singletons.  Each undersized group is moved to the
    admissible group it associates with most strongly, or to unit 0
    (plant-wide, connected to everything) when it associates with nothing.
    """
    labels = labels.copy()
    while True:
        uniq, counts = np.unique(labels[labels > 0], return_counts=True)
        small = uniq[counts < min_size]
        big = uniq[counts >= min_size]
        if small.size == 0 or big.size == 0:
            break
        moved = False
        for c in small:
            members = np.flatnonzero(labels == c)
            aff = {int(b): float(A[np.ix_(members, np.flatnonzero(labels == b))].sum())
                   for b in big}
            best = max(aff, key=aff.get) if aff else None
            labels[members] = best if (best is not None and aff[best] > 1e-9) else 0
            moved = True
        if not moved:
            break
    return labels


def score_partition(A: np.ndarray, labels: np.ndarray,
                    node_types: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Modularity × coverage × type-mixing, with the degenerate cases rejected.

    ``coverage`` is the fraction of tags the extractor actually parsed.  A field
    that reads a unit off 30 % of the tags and leaves the rest pooled in one
    bucket can score a deceptively high modularity on the 30 %; multiplying by
    coverage prices that in.

    ``type-mixing`` is ``1 − NMI(partition, node_types)``.  The single most
    common way for tag-schema induction to go wrong is to latch onto the
    *instrument class* field — ``FIT`` vs ``MV``, ``AIT`` vs ``P`` — instead of
    the area field.  That partition scores respectably on any association
    matrix, because flow transmitters really do correlate with flow transmitters,
    and it is completely useless as a process decomposition: it groups sensors by
    what they measure rather than by where they sit, so "intra-unit" stops
    meaning "same tank" and the inter-unit mask stops meaning transport.  A real
    process unit contains a *mix* of continuous sensors and discrete actuators,
    so a candidate that reproduces the type split is penalised in proportion to
    how exactly it reproduces it.
    """
    d = len(labels)
    assigned = labels > 0
    coverage = float(assigned.mean())
    n_units = int(len({int(v) for v in labels[assigned]}))
    ok = (n_units >= MIN_UNITS) and (n_units <= max(MIN_UNITS, int(d * MAX_UNIT_FRACTION)))
    q = modularity(A, labels)
    tmix = 1.0 - (_nmi(labels, node_types) if node_types is not None else 0.0)
    adj = q * tmix if q > 0 else q
    score = (adj * coverage if adj > 0 else adj) if ok else -np.inf
    return {"modularity": q, "coverage": coverage, "n_units": float(n_units),
            "type_mixing": tmix, "score": score, "admissible": float(ok)}


# ──────────────────────────────────────────────────────────────────────────────
# 3. COMMUNITY DETECTION (fallback and competitor)
# ──────────────────────────────────────────────────────────────────────────────

def detect_communities(A: np.ndarray, resolution: float = 1.0,
                       seed: int = 0) -> np.ndarray:
    """Greedy-modularity communities on the association matrix → labels (1-based).

    Uses networkx when available (its ``greedy_modularity_communities`` is the
    reference implementation of Clauset–Newman–Moore); otherwise falls back to a
    spectral bisection cascade so the module never hard-depends on networkx.
    """
    A = np.asarray(A, dtype=np.float64)
    A = 0.5 * (A + A.T)
    np.fill_diagonal(A, 0.0)
    d = A.shape[0]
    if d < 2 or A.sum() <= 1e-12:
        return np.ones(d, dtype=np.int64)
    try:
        import networkx as nx
        g = nx.from_numpy_array(A)
        comms = nx.community.greedy_modularity_communities(
            g, weight="weight", resolution=resolution)
        labels = np.zeros(d, dtype=np.int64)
        for c, nodes in enumerate(comms, start=1):
            for i in nodes:
                labels[i] = c
        return labels
    except Exception:                                   # pragma: no cover
        return _spectral_cascade(A, seed=seed)


def _spectral_cascade(A: np.ndarray, max_units: int = 8, seed: int = 0) -> np.ndarray:
    """Recursive Fiedler-vector bisection, accepting a split only if it raises Q."""
    rng = np.random.default_rng(seed)
    labels = np.ones(A.shape[0], dtype=np.int64)
    for _ in range(max_units - 1):
        best = (0.0, None)
        for c in np.unique(labels):
            idx = np.flatnonzero(labels == c)
            if len(idx) < 4:
                continue
            sub = A[np.ix_(idx, idx)]
            deg = sub.sum(1)
            L = np.diag(deg) - sub
            with np.errstate(all="ignore"):
                w, v = np.linalg.eigh(L + 1e-9 * np.eye(len(idx)))
            if v.shape[1] < 2:
                continue
            side = v[:, 1] > np.median(v[:, 1])
            if side.all() or (~side).all():
                side = rng.random(len(idx)) > 0.5
            trial = labels.copy()
            trial[idx[side]] = labels.max() + 1
            q = modularity(A, trial)
            if q > best[0]:
                best = (q, trial)
        if best[1] is None or best[0] <= modularity(A, labels):
            break
        labels = best[1]
    return labels


# ──────────────────────────────────────────────────────────────────────────────
# 4. FLOW ORDERING
# ──────────────────────────────────────────────────────────────────────────────

def channel_lead_lag(X: np.ndarray, max_lag: int = 60, lag_stride: int = 3,
                     max_rows: int = 40_000, min_r: float = 0.2
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Per-channel-pair best lag and the |correlation| that achieved it.

    Returns ``(lag (d, d) int, strength (d, d))``.  ``lag[i, j] > 0`` means
    channel i's movement is followed by channel j's — i is upstream of j.

    Vectorised over pairs: one (d, d) matmul per lag rather than a Python loop
    over d² pairs, which is what makes a channel-level analysis affordable at
    d = 93.
    """
    X = np.asarray(X, dtype=np.float64)
    X = X[np.isfinite(X).all(axis=1)]
    if len(X) > max_rows:
        X = X[:: int(np.ceil(len(X) / max_rows))]
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd < 1e-8, 1.0, sd)
    Z[:, sd < 1e-8] = 0.0
    n, d = Z.shape

    best = np.abs(Z.T @ Z / n)
    np.fill_diagonal(best, 0.0)
    lag = np.zeros((d, d), dtype=np.int64)
    for L in range(max(1, lag_stride), max_lag + 1, max(1, lag_stride)):
        if n - L < 100:
            break
        C = np.abs(Z[:-L].T @ Z[L:] / (n - L))       # rows lead columns by L
        up = C > best
        lag[up] = L
        best[up] = C[up]
        Ct = C.T                                      # columns lead rows by L
        up = Ct > best
        lag[up] = -L
        best[up] = Ct[up]
    best[best < min_r] = 0.0
    return lag, best


def order_units(X: np.ndarray, labels: np.ndarray, max_lag: int = 60,
                lag_stride: int = 3, max_rows: int = 40_000, min_r: float = 0.2
                ) -> Tuple[Dict[int, float], np.ndarray, np.ndarray, List[int]]:
    """Recover a flow coordinate per unit from channel-level lead–lag votes.

    For every cross-unit channel pair whose association reaches ``min_r``, the
    sign of the best lag votes on which unit is upstream.  Votes are weighted by
    the association strength that produced them and averaged into a unit-level
    matrix ``lead[u, v] ∈ [−1, 1]``; the flow coordinate is its row mean, so a
    unit that leads everything sits at the head of the train.

    Votes are taken at the **channel** level rather than between unit-mean
    signals because averaging a unit's sensors first destroys the evidence: a
    tank's level rises exactly while its outflow falls, so the two cancel in the
    mean and the unit's aggregate signal carries far less lead information than
    any of its channels do individually.  Measured on both plants, the unit-mean
    version left every unit below any usable confidence bar, while the
    channel-vote version separates the train cleanly.

    Returns (coordinate per unit id, the signed lead matrix, the unit COUPLING
    matrix, the unit ids in the matrix's row order).

    ``lead`` and ``coupling`` answer different questions and are both needed.
    ``lead[u, v]`` is how *consistently* u precedes v — a direction — and is near
    zero for a pair that moves together with no delay, however tightly coupled.
    ``coupling[u, v]`` is how *strongly* the two units' channels associate at
    their best lag, regardless of direction.  Direction orders the train;
    strength says which units are plumbed together.
    """
    units = sorted({int(c) for c in labels if c > 0})
    U = len(units)
    if U < 2:
        return {u: 0.0 for u in units}, np.zeros((U, U)), np.zeros((U, U)), units

    lag, w = channel_lead_lag(X, max_lag, lag_stride, max_rows, min_r)
    vote = np.sign(lag) * w                           # (d, d) signed, weighted

    lead = np.zeros((U, U))
    coupling = np.zeros((U, U))
    for a, u in enumerate(units):
        iu = np.flatnonzero(labels == u)
        for b, v in enumerate(units):
            if b <= a:
                continue
            jv = np.flatnonzero(labels == v)
            blk = w[np.ix_(iu, jv)]
            wt = blk.sum()
            val = float(vote[np.ix_(iu, jv)].sum() / wt) if wt > 1e-9 else 0.0
            lead[a, b], lead[b, a] = val, -val
            c = float(blk.mean())                     # per-pair mean association
            coupling[a, b] = coupling[b, a] = c

    coord = lead.mean(1)
    return ({u: float(coord[i]) for i, u in enumerate(units)}, lead, coupling, units)


def mutual_top_links(coupling: np.ndarray, units: Sequence[int], m: int = 2
                     ) -> Dict[Tuple[int, int], float]:
    """Unit pairs that are in each other's ``m`` most strongly coupled partners.

    Mutual rather than one-sided: a hub unit — the raw-water stage, which every
    downstream stage responds to — is the top partner of almost everything, so a
    one-sided rule connects it to the whole plant and the mask stops
    constraining anything (measured: 89 % of sensor pairs allowed, against 46 %
    with rank adjacency alone).  Requiring the preference to be reciprocated is
    the standard fix from kNN-graph construction and keeps the identified unit
    graph sparse enough to mean something.
    """
    U = len(units)
    if U < 2:
        return {}
    m = max(1, min(m, U - 1))
    top = {i: set(np.argsort(-coupling[i])[:m].tolist()) for i in range(U)}
    out: Dict[Tuple[int, int], float] = {}
    for i in range(U):
        for j in top[i]:
            if i != j and i in top[int(j)] and coupling[i, j] > 0:
                key = (min(units[i], units[int(j)]), max(units[i], units[int(j)]))
                out[key] = float(coupling[i, j])
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 5. THE TOPOLOGY OBJECT
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ProcessTopology:
    """Identified structure of a plant: node types, unit assignment, flow order.

    ``process_ids`` keeps the name the graph learner uses; 0 always means "not
    assigned to any unit" (plant-wide / unparsed) and is linked to everything by
    :meth:`inter_mask`, because a plant-wide tag genuinely can interact with any
    stage.

    ``rank`` is the position of each unit along the identified flow, so
    ``inter_mask(max_hop=1)`` means "one stage apart along the material path" on
    any plant — not "process ids differ by one", which only worked because SWaT
    happened to number its stages in flow order.
    """

    feature_names: List[str]
    process_ids: np.ndarray                     # (d,) int, 0 = unassigned
    node_types: np.ndarray                      # (d,) int, 0 = continuous, 1 = discrete
    unit_labels: Dict[int, str] = field(default_factory=dict)
    rank: Dict[int, int] = field(default_factory=dict)
    flow_coord: Dict[int, float] = field(default_factory=dict)
    unit_adj: Dict[Tuple[int, int], float] = field(default_factory=dict)
    provenance: Dict[str, object] = field(default_factory=dict)
    plant: str = "plant"

    # ── basics ───────────────────────────────────────────────────────────────
    @property
    def d(self) -> int:
        return len(self.feature_names)

    @property
    def processes(self) -> List[int]:
        return sorted({int(p) for p in self.process_ids})

    def label(self, unit: int) -> str:
        return self.unit_labels.get(int(unit), f"U{unit}")

    def _rank_vec(self) -> np.ndarray:
        """Flow rank per NODE; unassigned nodes get -1 (never 'adjacent' by rank)."""
        return np.array([self.rank.get(int(p), -1) for p in self.process_ids],
                        dtype=np.int64)

    # ── masks ────────────────────────────────────────────────────────────────
    def intra_mask(self) -> torch.Tensor:
        """(d, d) 1 where both nodes sit in the same identified unit."""
        p = torch.as_tensor(np.asarray(self.process_ids))
        return (p[:, None] == p[None, :]).float()

    def inter_mask(self, max_hop: int = 1, connect_global: bool = True) -> torch.Tensor:
        """(d, d) 1 between DIFFERENT units the identification says can interact.

        A unit pair is connected when EITHER
          * it carries direct transport evidence — the pair appears in
            ``unit_adj``, built from the strongest lead–lag couplings — OR
          * the two units are within ``max_hop`` positions of each other along
            the identified flow coordinate.

        Both are needed.  A linear flow coordinate is a good summary of a
        treatment train but cannot represent a recycle path (backwash and CIP
        return from the last stage to the middle of the plant), and those return
        edges are real pipes carrying real coupling.  The evidence-based term
        recovers them; the rank term fills in stages whose coupling is weak but
        whose adjacency is structural.

        Units left unordered (rank −1) are reachable from anywhere.  The mask is
        a HARD constraint — an edge it forbids can never be learned — so on an
        uncertain unit the permissive choice is the safe one: an over-permissive
        mask only leaves more work to the learner's top-k sparsity, while an
        over-restrictive one silently deletes a real dependency for good.
        """
        pid = torch.as_tensor(np.asarray(self.process_ids))
        r = torch.as_tensor(self._rank_vec())
        different = (pid[:, None] != pid[None, :])
        known = (r >= 0)
        near = (r[:, None] - r[None, :]).abs() <= max_hop
        m = (different & known[:, None] & known[None, :] & near).float()
        m = torch.maximum(m, (different & (~known[:, None] | ~known[None, :])).float())
        if self.unit_adj:
            ev = torch.zeros(self.d, self.d)
            for (u, v) in self.unit_adj:
                iu = torch.as_tensor(np.asarray(self.process_ids) == u)
                jv = torch.as_tensor(np.asarray(self.process_ids) == v)
                ev[iu[:, None] & jv[None, :]] = 1.0
                ev[jv[:, None] & iu[None, :]] = 1.0
            m = torch.maximum(m, ev * different.float())
        if connect_global:
            g = (pid == 0)
            m = torch.maximum(m, (different & (g[:, None] | g[None, :])).float())
        return m * (1.0 - torch.eye(self.d))

    # ── reporting ────────────────────────────────────────────────────────────
    def summary(self) -> str:
        lines = [f"ProcessTopology(plant={self.plant!r}, d={self.d}, "
                 f"units={len(self.processes)})",
                 f"  method       : {self.provenance.get('method', '?')}"
                 f"  (field={self.provenance.get('field', '-')})",
                 f"  modularity   : {self.provenance.get('modularity', float('nan')):.4f}"
                 f"  (z={self.provenance.get('symbolic_z', float('nan')):.1f})"
                 f"   coverage {self.provenance.get('coverage', float('nan')):.0%}"
                 f"   order-conf {self.provenance.get('order_confidence', float('nan')):.2f}"]
        order = sorted(self.processes, key=lambda u: (self.rank.get(u, 10 ** 6), u))
        for p in order:
            m = self.process_ids == p
            n_c = int(((self.node_types == 0) & m).sum())
            n_d = int(((self.node_types == 1) & m).sum())
            lines.append(f"  #{self.rank.get(p, -1):<3} {self.label(p):<14} "
                         f"n={int(m.sum()):<4} continuous={n_c:<4} discrete={n_d:<4} "
                         f"flow={self.flow_coord.get(p, float('nan')):+.3f}")
        for w in self.provenance.get("warnings", []):
            lines.append(f"  ! {w}")
        return "\n".join(lines)

    def agreement_with(self, reference_ids: Sequence[int]) -> Dict[str, float]:
        """Adjusted Rand index / NMI against a documented stage assignment.

        Only for validating the identification against a plant whose layout is
        published — never used to build the topology.
        """
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        ref = np.asarray(reference_ids)
        return {"ari": float(adjusted_rand_score(ref, self.process_ids)),
                "nmi": float(normalized_mutual_info_score(ref, self.process_ids))}


# ──────────────────────────────────────────────────────────────────────────────
# 6. THE ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────

def identify_topology(
    X_normal: np.ndarray,
    feature_names: Sequence[str],
    plant: str = "plant",
    discrete_max_unique: int = 6,
    max_lag: int = 60,
    top_transport: int = 2,
    assoc_threshold: float = 0.2,
    verbose: bool = True,
) -> ProcessTopology:
    """Identify node types, process units and flow order from tags + clean data.

    ``X_normal`` must be **clean normal** rows only: the association matrix, the
    unit partition and the lead–lag ordering are all fitted on it, so attack data
    here leaks labels into the model's structure.
    """
    names = [str(c).strip() for c in feature_names]
    X = np.asarray(X_normal, dtype=np.float64)
    if X.shape[1] != len(names):
        raise ValueError(f"X has {X.shape[1]} columns, {len(names)} names given")

    types = infer_node_types(X, names, discrete_max_unique)
    A = association_matrix(X, types, threshold=assoc_threshold)

    # ── candidate partitions ────────────────────────────────────────────────
    cands: List[Tuple[str, np.ndarray, List[str], Dict[str, float]]] = []
    for f in induce_tag_fields():
        ids, labels = labels_from_values(f.apply(names))
        sc = score_partition(A, ids, types)
        if np.isfinite(sc["score"]):
            cands.append((f.name, ids, labels, sc))
    cands.sort(key=lambda c: -c[3]["score"])

    # Community detection is the FALLBACK, not a competitor: it is fitted to
    # maximise the very quantity a comparison would use, so a fixed partition
    # cannot win that contest even when it is right.  The symbolic partition is
    # admitted on its own merits — a permutation test against a random
    # relabelling of the same shape — and communities are used only when no tag
    # field passes.
    comm = merge_singletons(A, detect_communities(A))
    comm_sc = score_partition(A, comm, types)
    comm_labels = ["<unassigned>"] + [f"C{c}" for c in sorted({int(v) for v in comm if v > 0})]

    warns: List[str] = []
    sym_z = (modularity_z(A, cands[0][1], seed=0) if cands else -np.inf)
    if cands and sym_z >= SYMBOLIC_MIN_Z:
        field_name, ids, labels, sc = cands[0]
        method = "tag-schema induction"
    elif comm_sc["admissible"]:
        field_name, ids, labels, sc = "-", comm, comm_labels, comm_sc
        method = "association-graph communities"
        warns.append(f"no tag field explained the association structure "
                     f"(best z={sym_z:.1f} < {SYMBOLIC_MIN_Z}); units are "
                     f"data-derived communities with no operator-facing names")
    elif cands:
        field_name, ids, labels, sc = cands[0]
        method = "tag-schema induction (community fallback inadmissible)"
        warns.append(f"weak evidence for the chosen tag field (z={sym_z:.1f}) and "
                     f"no admissible community partition; treat the unit "
                     f"assignment as provisional")
    else:
        ids = np.zeros(len(names), dtype=np.int64)
        labels, field_name, method = ["<unassigned>"], "-", "none (single unit)"
        sc = {"modularity": 0.0, "coverage": 0.0, "n_units": 1.0}
        warns.append("neither tags nor data supported a decomposition; every "
                     "sensor falls into one unit and the intra/inter split "
                     "degenerates to 'all edges are intra'")

    # A symbolic "unit" with a single member is a plant-wide tag that happens to
    # own a distinct prefix (a leak detector, a totalised demand), not a process
    # area.  Demote it to unit 0, which inter_mask links to every stage — the
    # right structure for a global measurement, and one fewer singleton in the
    # flow tournament.
    ids = ids.copy()
    for u, c in zip(*np.unique(ids[ids > 0], return_counts=True)):
        if c < MIN_UNIT_SIZE:
            ids[ids == u] = 0

    unit_labels = {i: labels[i] for i in range(len(labels))}

    # ── flow ordering ───────────────────────────────────────────────────────
    coord, lead, coupling, units = order_units(X, ids, max_lag=max_lag)
    # A unit is ordered when at least one of its pairwise votes is decisive; a
    # unit whose every comparison is a coin flip genuinely floats and is better
    # reported as unordered than pinned to an arbitrary position.
    strength = {u: float(np.abs(lead[i]).max()) if len(units) > 1 else 0.0
                for i, u in enumerate(units)}
    # DESCENDING: lead[u, v] > 0 means u precedes v, so the unit that leads
    # everything has the LARGEST coordinate and belongs at the head of the train.
    # Verified against a synthetic chain with a known delay in
    # tests/test_new_modules.py — an ascending sort reverses the identified train.
    ordered = sorted(units, key=lambda u: -coord[u])
    rank = {u: i for i, u in enumerate(ordered)}
    weak = [unit_labels.get(u, str(u)) for u in units if strength[u] < ORDER_MIN_VOTE]
    for u in units:
        if strength[u] < ORDER_MIN_VOTE:
            rank[u] = -1
    off = ~np.eye(len(units), dtype=bool)
    order_conf = float(np.abs(lead[off]).mean()) if len(units) > 1 else 0.0

    # Evidence-based unit adjacency: mutually top-coupled unit pairs.  This is
    # what represents a recycle loop; the rank term in inter_mask cannot,
    # because no linear coordinate can put the last stage next to the middle one.
    unit_adj = mutual_top_links(coupling, units, top_transport)
    if weak:
        warns.append(f"{len(weak)} unit(s) show no consistent lead-lag direction "
                     f"({', '.join(weak[:6])}); left unordered, so inter_mask "
                     f"connects them to every stage")

    topo = ProcessTopology(
        feature_names=names, process_ids=ids, node_types=types,
        unit_labels=unit_labels, rank=rank, flow_coord=coord, unit_adj=unit_adj,
        provenance={"method": method, "field": field_name,
                    "modularity": sc["modularity"], "coverage": sc["coverage"],
                    "symbolic_z": sym_z,
                    "community_modularity": comm_sc["modularity"],
                    "order_confidence": order_conf,
                    "n_candidates": len(cands),
                    "top_candidates": [(c[0], round(c[3]["score"], 4),
                                        int(c[3]["n_units"])) for c in cands[:5]],
                    "lead_matrix": lead, "lead_units": units,
                    "warnings": warns},
        plant=plant)
    if verbose:
        print(topo.summary())
    return topo


# ──────────────────────────────────────────────────────────────────────────────
# 7. VALIDATION REFERENCES (never used to build a topology)
# ──────────────────────────────────────────────────────────────────────────────

_SWAT_REF = re.compile(r"^([A-Z]+)(\d)(\d{2})$")
_WADI_REF = re.compile(r"^(\d)([A-Z]?)_")


def documented_stage_ids(names: Sequence[str], plant: str) -> np.ndarray:
    """The published stage of each tag, for ``ProcessTopology.agreement_with``.

    This is the plant-specific regex the rest of the module exists to avoid.  It
    is kept in one clearly-marked place so an evaluation can quantify how well
    the general method recovers a documented layout, and so that nothing in the
    identification path can accidentally import it.
    """
    out = []
    for n in names:
        s = str(n).strip().upper()
        if plant.lower() == "swat":
            m = _SWAT_REF.match(s)
            out.append(int(m.group(2)) if m else 0)
        else:
            m = _WADI_REF.match(s)
            out.append(int(m.group(1)) if m else 0)
    return np.array(out, dtype=np.int64)


# ──────────────────────────────────────────────────────────────────────────────
# 8. CACHING
# ──────────────────────────────────────────────────────────────────────────────

DEFAULT_TOPO_CACHE = "checkpoints/topology"


def _cache_key(names: Sequence[str], X: np.ndarray) -> str:
    """Covers the tag list, the array shape and a stride-sampled view of the data.

    A different split, plant or preprocessing therefore cannot silently reuse
    another's topology, while a re-run on the same inputs hits the cache.
    """
    import hashlib
    h = hashlib.sha1()
    h.update("|".join(map(str, names)).encode())
    h.update(np.asarray(X.shape, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(X[:: max(1, len(X) // 50)], dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def load_or_identify(plant: str, X_normal: np.ndarray, names: Sequence[str],
                     cache_dir: str = DEFAULT_TOPO_CACHE, verbose: bool = True,
                     **kw) -> ProcessTopology:
    """Identify the topology, or reuse a cached identification of the same inputs.

    Identification is deterministic and takes 30-80 s on these plants, so caching
    it keeps a 25-run ablation grid from spending an hour re-deriving the same
    six units.  Delete the cache directory after changing ``topo_ident`` or
    ``assoc``.
    """
    import os
    import pickle
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{plant}_{_cache_key(names, X_normal)}.pkl")
    if os.path.exists(path):
        try:
            with open(path, "rb") as f:
                topo = pickle.load(f)
            if verbose:
                print(f"[topology] cached: {path}")
                print(topo.summary())
            return topo
        except Exception as e:                       # pragma: no cover
            warnings.warn(f"could not read topology cache {path}: {e}; re-identifying")
    topo = identify_topology(X_normal, names, plant=plant, verbose=verbose, **kw)
    with open(path, "wb") as f:
        pickle.dump(topo, f)
    if verbose:
        print(f"[topology] cached -> {path}")
    return topo

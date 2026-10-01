"""
graph.py
========
The graph half of the detector (§IV-2): a base graph built from clean normal
data, a process-aware learner that refines it per window, and a light GraphSAGE
stack that propagates node states over it.

Three pieces, cheapest first
----------------------------
``build_base_graph``          a (d, d) affinity fitted on clean normal rows,
                              masked to the pairs the identified topology says
                              can physically interact.  Five constructions are
                              offered: ``corr`` (the type-aware association of
                              ``assoc``), ``lagged``, ``partial``, plus the two
                              CONTROLS ``random`` (degree- and weight-matched)
                              and ``none`` (zero).  ``random`` and ``none``
                              exist so "the base graph carries information" is a
                              measurement rather than an assumption.

``ProcessAwareGraphLearner``  a learned, input-conditioned adjacency with two
                              relation types (intra-unit, inter-unit) and an
                              optional unit-level "patch" attention.  The base
                              graph enters as an additive, learnable-gain logit
                              bias rather than a hard mask, so the model starts
                              from process knowledge and can still outgrow it.

``LightSAGE``                 relation-typed mean-aggregator GraphSAGE.  Dense
                              (d ≤ 93 here, so a (d, d) matmul beats
                              gather/scatter) and differentiable end-to-end
                              through the learned adjacency, which a rebuilt
                              ``edge_index`` would not be.

Why the adjacency is masked at all
----------------------------------
Correlation links the first stage to the last because both follow the same daily
duty cycle.  That edge carries no causal information and, worse, it competes for
the same top-k attention budget as the pump→flow edge two metres downstream.
The mask from ``ProcessTopology.inter_mask`` is derived, not written by hand —
see ``topo_ident`` — so this stays plant-agnostic.
"""
from __future__ import annotations

import warnings
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .assoc import association_matrix, lagged_association, partial_association
from .topo_ident import ProcessTopology

BASE_GRAPH_KINDS = ("corr", "lagged", "partial", "random", "none")


# ──────────────────────────────────────────────────────────────────────────────
# 1. BASE GRAPH
# ──────────────────────────────────────────────────────────────────────────────

def _postprocess(A: np.ndarray, topo: ProcessTopology, threshold: float,
                 top_k: Optional[int], max_hop: int) -> np.ndarray:
    """Mask to plausible pairs, drop weak edges, keep the k strongest, symmetrise.

    Shared by every construction so the variants differ ONLY in how the
    association itself is measured.
    """
    d = topo.d
    A = np.clip(np.abs(np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)), 0.0, 1.0)
    np.fill_diagonal(A, 0.0)
    allowed = (topo.intra_mask() + topo.inter_mask(max_hop)).numpy()
    A = A * (allowed > 0)
    A[A < threshold] = 0.0
    if top_k is not None and top_k < d:
        keep = np.zeros_like(A, dtype=bool)
        np.put_along_axis(keep, np.argsort(-A, axis=1)[:, :top_k], True, axis=1)
        A = A * (keep | keep.T)                     # symmetric union
    return 0.5 * (A + A.T)


def random_base_graph(reference: np.ndarray, topo: ProcessTopology, seed: int = 0,
                      max_hop: int = 1) -> np.ndarray:
    """A CONTROL, not a method.

    Same edge count and the same multiset of edge weights as ``reference``,
    placed uniformly at random among the pairs the topology allows.  If the model
    does as well with this as with the measured graph, the base graph is not
    carrying information and the paper should say so.
    """
    d = topo.d
    allowed = (topo.intra_mask() + topo.inter_mask(max_hop)).numpy()
    np.fill_diagonal(allowed, 0.0)
    iu = np.triu_indices(d, k=1)
    cand = np.flatnonzero(allowed[iu] > 0)
    w = reference[iu]
    w = w[w > 0]
    n_edge = min(len(w), len(cand))
    rng = np.random.default_rng(seed)
    A = np.zeros((d, d))
    if n_edge:
        pick = rng.choice(cand, size=n_edge, replace=False)
        A[iu[0][pick], iu[1][pick]] = rng.permutation(w)[:n_edge]
    return A + A.T


def build_base_graph(X_normal: np.ndarray, topo: ProcessTopology, kind: str = "corr",
                     threshold: float = 0.3, top_k: Optional[int] = 8, max_hop: int = 1,
                     max_lag: int = 30, lag_stride: int = 3, shrinkage: float = 0.05,
                     seed: int = 0, verbose: bool = True) -> torch.Tensor:
    """Dispatch to one construction.  Returns (d, d) float32 in [0, 1]."""
    if kind not in BASE_GRAPH_KINDS:
        raise ValueError(f"kind must be one of {BASE_GRAPH_KINDS}, got {kind!r}")
    if kind == "none":
        if verbose:
            print("[base-graph] none: zero adjacency — the learner starts from "
                  "the topology mask alone (CONTROL)")
        return torch.zeros(topo.d, topo.d)

    if kind == "corr":
        A = _postprocess(association_matrix(X_normal, topo.node_types),
                         topo, threshold, top_k, max_hop)
    elif kind == "lagged":
        A = _postprocess(lagged_association(X_normal, topo.node_types, max_lag, lag_stride),
                         topo, threshold, top_k, max_hop)
    elif kind == "partial":
        A = _postprocess(partial_association(X_normal, shrinkage),
                         topo, min(threshold, 0.15), top_k, max_hop)
    else:                                            # random control, matched to corr
        ref = _postprocess(association_matrix(X_normal, topo.node_types),
                           topo, threshold, top_k, max_hop)
        A = random_base_graph(ref, topo, seed, max_hop)

    if verbose:
        nz = int((A > 0).sum())
        iso = int((A.sum(1) == 0).sum())
        print(f"[base-graph] {kind}: {nz} nonzero entr(ies) "
              f"({nz / max(topo.d ** 2, 1):.2%} density), mean weight "
              f"{A[A > 0].mean() if nz else 0:.3f}, {iso}/{topo.d} isolated node(s)")
    return torch.from_numpy(A).float()


def adjacency_to_edge_index(A: torch.Tensor, threshold: float = 0.0
                            ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dense (d, d) → (edge_index (2, E), edge_weight (E,))."""
    src, dst = torch.nonzero(A.detach() > threshold, as_tuple=True)
    return torch.stack([src, dst], dim=0).long(), A.detach()[src, dst]


# ──────────────────────────────────────────────────────────────────────────────
# 2. IN-WINDOW CORRELATION
# ──────────────────────────────────────────────────────────────────────────────

def segment_correlation(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """(B, L, d) → (B, d, d): |Pearson r| computed WITHIN this window.

    The node encoder is channel-independent — it reads each sensor's own order
    statistics and never mixes channels — so attention between two node
    embeddings can learn "sensors with these marginal profiles are usually
    connected" but cannot see whether they actually moved together *here*.  This
    term is what makes the per-window graph mean anything: an attack that
    decouples two sensors changes their in-window correlation immediately, even
    while both marginals still look normal.

    Constant channels get r = 0 rather than a divide-by-zero, which is the right
    neutral answer: no evidence of coupling either way.
    """
    z = x - x.mean(dim=1, keepdim=True)
    sd = z.std(dim=1, keepdim=True, unbiased=False)
    z = torch.where(sd.expand_as(z) < eps, torch.zeros_like(z), z / sd.clamp_min(eps))
    return torch.einsum("bld,ble->bde", z, z).div(x.shape[1]).abs().clamp(0.0, 1.0)


# ──────────────────────────────────────────────────────────────────────────────
# 3. NODE ENCODER
# ──────────────────────────────────────────────────────────────────────────────

class WindowNodeStats(nn.Module):
    """(B, L, d) → (B, d, F).

    Order statistics plus a short causal convolution over the window tail, rather
    than a per-node RNN: window-length agnostic, cheap, and these are the
    quantities process rules key off (level, spread, last step, jitter).
    """

    N_STATS = 7

    def __init__(self, out_dim: int = 32, conv_taps: int = 5, dropout: float = 0.1):
        super().__init__()
        self.conv_taps, self.out_dim = conv_taps, out_dim
        self.tail = nn.Conv1d(1, 8, kernel_size=conv_taps, bias=False)
        self.proj = nn.Sequential(nn.LayerNorm(self.N_STATS + 8),
                                  nn.Linear(self.N_STATS + 8, out_dim),
                                  nn.GELU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, W, d = x.shape
        xc = x.transpose(1, 2)                                      # (B, d, W)
        last = xc[..., -1]
        zero = torch.zeros_like(last)
        stats = torch.stack([
            last, xc.mean(-1), xc.std(-1, unbiased=False), xc.amin(-1), xc.amax(-1),
            (last - xc[..., -2]) if W > 1 else zero,
            xc.diff(dim=-1).abs().mean(-1) if W > 1 else zero,
        ], dim=-1)                                                  # (B, d, 7)
        t = min(self.conv_taps, W)
        tail = xc[..., -t:]
        if t < self.conv_taps:
            tail = F.pad(tail, (self.conv_taps - t, 0))
        tail = self.tail(tail.reshape(B * d, 1, self.conv_taps)).reshape(B, d, -1)
        return self.proj(torch.cat([stats, tail], dim=-1))          # (B, d, F)


# ──────────────────────────────────────────────────────────────────────────────
# 4. THE LEARNER
# ──────────────────────────────────────────────────────────────────────────────

class ProcessAwareGraphLearner(nn.Module):
    """Learns a per-window adjacency with two relation types and two attention levels.

    Node embedding
        e_i = free_i + type_emb[t_i] + unit_emb[u_i] (+ state projection)

    Level 1 — relation-typed node attention
        intra-unit pairs use (W_q^in,  W_k^in); inter-unit pairs use
        (W_q^out, W_k^out).  Separate projections because "two sensors on the
        same tank" and "a pump feeding the next stage" are different relations;
        one shared projection has to average them and learns neither well.

    Level 2 — unit ("patch") attention
        Each identified unit is one patch.  Nodes are mean-pooled into U unit
        tokens, attention runs over the U × U grid and is broadcast back as a
        bias on every inter-unit node pair.  Cost O(U²) rather than O(d²), and it
        gives an explicit "which stage is talking to which stage right now"
        signal that the graph-level explanation reads directly.

    Biases
        The base graph and the in-window correlation each enter as an additive
        logit bias with its own learnable per-head gain.  They are separate
        parameters on purpose: the base graph is a fixed dataset-level affinity,
        the correlation is a per-window measurement, and the model should be free
        to trust them by different amounts.

    ``normalize_logits`` holds the learned score at unit scale before those fixed
    biases are added.  Without it the learned logits simply grow during training
    while the gains stay near 1, so both biases are progressively drowned out and
    the graph stops responding to in-window evidence.  The divisor is detached,
    so this rescales without fighting the gradient that produced the scores.
    """

    def __init__(self, topology: ProcessTopology, base_adj: Optional[torch.Tensor] = None,
                 emb_dim: int = 64, n_heads: int = 4, top_k: Optional[int] = 10,
                 state_dim: int = 0, use_patch_attention: bool = True, max_hop: int = 1,
                 dropout: float = 0.0, temperature: float = 1.0,
                 normalize_logits: bool = True):
        super().__init__()
        d = topology.d
        if emb_dim % n_heads:
            raise ValueError(f"emb_dim={emb_dim} must be divisible by n_heads={n_heads}")
        self.d, self.n_heads, self.head_dim = d, n_heads, emb_dim // n_heads
        self.top_k, self.temperature = top_k, temperature
        self.use_patch_attention, self.normalize_logits = use_patch_attention, normalize_logits

        units = topology.processes
        self.register_buffer("node_types", torch.as_tensor(topology.node_types).long())
        self.register_buffer("intra_mask", topology.intra_mask())
        self.register_buffer("inter_mask", topology.inter_mask(max_hop))
        allowed = ((self.intra_mask + self.inter_mask + torch.eye(d)) > 0).float()
        self.register_buffer("allowed_mask", allowed)
        self.register_buffer("base_adj", (base_adj if base_adj is not None
                                          else torch.zeros(d, d)).float())
        self.base_gain = nn.Parameter(torch.ones(n_heads))
        self.corr_gain = nn.Parameter(torch.ones(n_heads))

        u2i = {u: i for i, u in enumerate(units)}
        self.n_units = len(units)
        patch_idx = torch.as_tensor([u2i[int(u)] for u in topology.process_ids]).long()
        self.register_buffer("patch_idx", patch_idx)
        onehot = F.one_hot(patch_idx, self.n_units).float()
        self.register_buffer("patch_pool", onehot / onehot.sum(0).clamp(min=1))

        self.free_emb = nn.Parameter(torch.randn(d, emb_dim) * 0.02)
        self.type_emb = nn.Embedding(int(topology.node_types.max()) + 1, emb_dim)
        self.unit_emb = nn.Embedding(self.n_units, emb_dim)
        self.emb_norm = nn.LayerNorm(emb_dim)
        self.state_dim = state_dim
        if state_dim > 0:
            self.state_proj = nn.Sequential(nn.LayerNorm(state_dim),
                                            nn.Linear(state_dim, emb_dim))

        self.q_intra = nn.Linear(emb_dim, emb_dim, bias=False)
        self.k_intra = nn.Linear(emb_dim, emb_dim, bias=False)
        self.q_inter = nn.Linear(emb_dim, emb_dim, bias=False)
        self.k_inter = nn.Linear(emb_dim, emb_dim, bias=False)
        if use_patch_attention:
            self.q_patch = nn.Linear(emb_dim, emb_dim, bias=False)
            self.k_patch = nn.Linear(emb_dim, emb_dim, bias=False)
            self.patch_gain = nn.Parameter(torch.ones(n_heads))
        self.drop = nn.Dropout(dropout)

    # ── helpers ─────────────────────────────────────────────────────────────
    def _embed(self, state: Optional[torch.Tensor]) -> torch.Tensor:
        e = (self.free_emb + self.type_emb(self.node_types)
             + self.unit_emb(self.patch_idx)).unsqueeze(0)          # (1, d, E)
        if state is not None and self.state_dim > 0:
            e = e + self.state_proj(state)                          # (B, d, E)
        return self.emb_norm(e)

    def _heads(self, t: torch.Tensor) -> torch.Tensor:
        B, d, E = t.shape
        return t.view(B, d, self.n_heads, self.head_dim).transpose(1, 2)

    def _scores(self, e, q, k) -> torch.Tensor:
        return self._heads(q(e)) @ self._heads(k(e)).transpose(-1, -2) / (self.head_dim ** 0.5)

    # ── forward ─────────────────────────────────────────────────────────────
    def forward(self, state: Optional[torch.Tensor] = None, hard_topk: bool = True,
                corr: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        e = self._embed(state)
        s_intra = self._scores(e, self.q_intra, self.k_intra)
        s_inter = self._scores(e, self.q_inter, self.k_inter)

        patch = None
        if self.use_patch_attention:
            tok = self.patch_pool.t() @ e                           # (B, U, E)
            patch = (self._heads(self.q_patch(tok)) @ self._heads(self.k_patch(tok))
                     .transpose(-1, -2) / (self.head_dim ** 0.5))    # (B, H, U, U)
            bias = patch[..., self.patch_idx, :][..., :, self.patch_idx]
            s_inter = s_inter + self.patch_gain.view(1, -1, 1, 1) * bias

        im = self.intra_mask.view(1, 1, self.d, self.d)
        om = self.inter_mask.view(1, 1, self.d, self.d)
        logits = s_intra * im + s_inter * om

        if self.normalize_logits:
            allow_f = self.allowed_mask.view(1, 1, self.d, self.d)
            n_allow = allow_f.sum().clamp(min=1.0)
            mean = (logits * allow_f).sum(dim=(-2, -1), keepdim=True) / n_allow
            var = (((logits - mean) * allow_f) ** 2).sum(dim=(-2, -1), keepdim=True) / n_allow
            logits = logits / var.sqrt().clamp_min(1e-6).detach()

        logits = logits + self.base_gain.view(1, -1, 1, 1) * self.base_adj
        if corr is not None:
            logits = logits + self.corr_gain.view(1, -1, 1, 1) * corr.unsqueeze(1)
        logits = logits / self.temperature

        neg = torch.finfo(logits.dtype).min
        allow = self.allowed_mask.view(1, 1, self.d, self.d).expand_as(logits)
        logits = logits.masked_fill(allow == 0, neg)
        if hard_topk and self.top_k is not None and self.top_k < self.d:
            k = min(self.top_k, int(self.allowed_mask.sum(-1).max().item()))
            kth = logits.topk(k, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < kth, neg)

        A = self.drop(torch.softmax(logits, dim=-1))
        ent = -(A.clamp_min(1e-9).log() * A).sum(-1).mean()
        return {"A": A, "A_intra": A * im, "A_inter": A * om,
                "entropy": ent, "patch": patch}

    @torch.no_grad()
    def export_adjacency(self, state: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(d, d) head- and batch-averaged, symmetrised adjacency."""
        A = self.forward(state)["A"].mean(dim=(0, 1))
        return 0.5 * (A + A.t())


# ──────────────────────────────────────────────────────────────────────────────
# 5. LIGHT GRAPHSAGE
# ──────────────────────────────────────────────────────────────────────────────

class LightSAGE(nn.Module):
    """Relation-typed mean-aggregator GraphSAGE, dense form.

        h' = LayerNorm( res(h) + Drop(GELU( W_self h + W_in Ā_in h + W_out Ā_out h )) )

    GraphSAGE's aggregate-then-concatenate form is used rather than a GAT layer
    because the attention is already where it belongs — in the *learner* that
    produced A.  Stacking a second attention inside the propagation would make
    the graph-level explanation ambiguous (two attention maps, neither of which
    is "the graph") for no measured gain.

    Ā is the row-normalised relation slice, so a hub with 10 neighbours and a
    leaf with 1 send messages of the same scale; without it a hub's message is an
    order of magnitude larger and the layer's output is dominated by degree
    rather than by state.

    Dense because d ≤ 93 here: a (d, d) matmul is cheaper than gather/scatter at
    this size and keeps the learned A differentiable end-to-end.
    """

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.w_self = nn.Linear(in_dim, out_dim)
        self.w_in = nn.Linear(in_dim, out_dim, bias=False)
        self.w_out = nn.Linear(in_dim, out_dim, bias=False)
        self.res = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _aggregate(A: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Head-averaged, row-normalised neighbourhood mean.  A (B|1,H,d,d), h (B,d,F)."""
        A = A.mean(dim=1)                                           # (B|1, d, d)
        A = A / A.sum(-1, keepdim=True).clamp_min(1e-6)
        if A.shape[0] == 1 and h.shape[0] != 1:
            A = A.expand(h.shape[0], -1, -1)
        return torch.bmm(A, h)

    def forward(self, h: torch.Tensor, A_in: torch.Tensor, A_out: torch.Tensor) -> torch.Tensor:
        m = (self.w_self(h) + self.w_in(self._aggregate(A_in, h))
             + self.w_out(self._aggregate(A_out, h)))
        return self.norm(self.res(h) + self.drop(F.gelu(m)))


# ──────────────────────────────────────────────────────────────────────────────
# 6. GRAPH-STATE DIAGNOSTICS
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def graph_deviation(A: torch.Tensor, A_ref: torch.Tensor, per_edge: bool = False
                    ) -> torch.Tensor:
    """L1 distance of a per-window graph from a clean-operation reference graph.

    ``A`` (B, H, d, d) is head-averaged and symmetrised first.  With
    ``per_edge`` the (B, d, d) matrix is returned so the graph-level explanation
    can name *which* coupling moved; otherwise the (B,) mean.

    This is a *state* detector, unlike a within-window drift measure: most
    SWaT/WADI attacks outlast one window, so a difference between consecutive
    sub-windows vanishes in the body of an incident while a distance from healthy
    stays elevated throughout.
    """
    Am = A.mean(dim=1)
    Am = 0.5 * (Am + Am.transpose(-1, -2))
    D = (Am - A_ref.view(1, *A_ref.shape)).abs()
    return D if per_edge else D.mean(dim=(1, 2))


def standardize_deviation(D: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor,
                          reduce: str = "max") -> torch.Tensor:
    """Per-edge z-score of a deviation against its clean-data variability.

    The standardisation is not cosmetic.  An in-window correlation estimated from
    L samples has a per-edge noise floor of ~1/√(L−3); a localised attack moves
    ONE edge, so averaging |ΔA| over d² edges buries a signal of order 1/d² under
    that floor.  Scoring each edge against its own normal-operation variability
    and taking the worst one recovers it.

    ``reduce='max'`` localises a single broken coupling; ``'mean'`` responds to a
    diffuse reorganisation across many edges.
    """
    Z = (D - mu) / sd.clamp_min(1e-8)
    return Z.amax(dim=(1, 2)) if reduce == "max" else Z.mean(dim=(1, 2))

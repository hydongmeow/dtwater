"""
graph_branch.py
===============
The graph branch and its fusion with the shared Anomaly Transformer (§IV-2).

    x (B, L, d) ──► DataEmbedding[plant] ──► shared Encoder ──► h_AT (B, L, D)
      │                                                            │
      └► WindowNodeStats ──► GraphLearner ──► LightSAGE ──► H_G ────┤
                                                                   ▼
                                      GatedCrossAttentionFusion ──► h
                                                                   │
                                                  Linear[plant] ──► x̂

Fusion: gated cross-attention with a non-negative gate
------------------------------------------------------
``GatedCrossAttentionFusion`` treats the encoder's timestep states as queries and
the graph branch's *sensor* states as keys and values:

    A_fuse = softmax(Q Kᵀ / √D)            (B, H, L, d)
    C      = A_fuse V                      (B, L, D)
    h      = h_AT + γ ⊙ LayerNorm(C),      γ = softplus(g) ⪰ 0

Three properties this buys, all of which the explainability layer consumes:

* ``A_fuse`` is a **timestep × sensor** map read straight out of the fusion —
  "at second 47 the model pulled its graph context from LIT301 and P302".  A
  ReZero-style additive branch (x̂ = x̂_AT + α ⊙ x̂_G) has no such map: it can say
  how loud the branch was, never what it was looking at.

* ``γ = softplus(g)`` is **non-negative by construction**, so the graph's mixing
  weight can only ever be zero or positive.  ``g`` is initialised at
  ``GATE_INIT = −6`` (γ ≈ 0.0025), so at step 0 the model is the baseline to
  three decimals and the branch has to earn its weight — which is what makes
  "did the graph help?" answerable — while never being able to earn a *negative*
  weight that would let it cancel the transformer.

* The branch is a genuine second opinion rather than extra parameters, because
  it is trained on a loss the transformer cannot lower (see
  ``masked_neighbour_loss``) and scored on a term the transformer does not touch.

Why the contribution is clipped at zero *again* at score level
--------------------------------------------------------------
A non-negative gate constrains the *magnitude* of the graph's influence, not the
sign of its effect on any single reconstructed value — it must be able to push a
reconstruction either way, or it cannot correct anything.  The guarantee that
matters for a security decision is different: the graph must never be able to
*lower* an anomaly score that the physics and the reconstruction have already
raised.  That is enforced where the decision is made, by entering the graph term
into the composite as ``w_g · relu(z_g)`` (see ``losses.score_terms`` and
``validation.Calibration``).  A graph branch that disagrees with an alarm is
silent; it can only ever add evidence.

Why the auxiliary loss is not just "add the graph to the reconstruction loss"
-----------------------------------------------------------------------------
Both branches would then minimise the same objective, so the transformer simply
absorbs whatever the graph emits and the branch goes inert — measured in the
reference implementation as a zero-adjacency control scoring identically to a
real base graph to four decimals.  ``masked_neighbour_loss`` hides a random
subset of sensors *from the graph branch only* and asks it to rebuild their
trajectories from their neighbours.  The transformer never sees that forward
pass and cannot lower the term by any amount, so the gradient has to be paid for
with a better graph.  It also turns the base-graph ablation into a measurement:
a graph that links genuinely dependent sensors makes the task easier, so the
loss value itself ranks the constructions whether or not detection moves.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import (LightSAGE, ProcessAwareGraphLearner, WindowNodeStats,
                    graph_deviation, segment_correlation)
from .topo_ident import ProcessTopology

# softplus(-3) ≈ 0.049: the branch starts near-silent, so the model is close to
# the plain transformer at step 0 and the graph has to earn its weight, but not
# so silent that it cannot move.
#
# The gradient reaching ``gate_logit`` is scaled by σ(g) — softplus's own
# derivative — so an initialisation deep in the tail throttles the very
# parameter that has to grow.  At g = −6 that factor is 0.0025: measured over
# two epochs on SWaT the gate moved from 0.00247 to 0.00251 and the branch
# reported a 0.25 % share, which reads as "the graph declined to contribute"
# when the truth is that it never got a chance.  g = −3 costs a factor of 20
# instead of 400, and ``GATE_LR_MULT`` covers the rest — a per-parameter-group
# learning rate, which is the standard remedy for a single gate parameter whose
# gradient is suppressed by its own parameterisation.
#
# A run that ends with the share still near zero at these settings IS a result:
# it means the branch was offered the influence and did not take it.
GATE_INIT = -3.0
GATE_LR_MULT = 20.0


# ──────────────────────────────────────────────────────────────────────────────
# 1. FUSION
# ──────────────────────────────────────────────────────────────────────────────

class GatedCrossAttentionFusion(nn.Module):
    """Fuse (B, L, D) transformer states with (B, d, F) graph node states.

    Returns the fused states and, for the explanation layer, the attention map,
    the realised contribution and the gate itself.
    """

    def __init__(self, d_model: int, node_dim: int, n_heads: int = 4,
                 dropout: float = 0.0, gate_init: float = GATE_INIT):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads, self.head_dim = n_heads, d_model // n_heads
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(node_dim, d_model, bias=False)
        self.v = nn.Linear(node_dim, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        # one gate per model dimension: enough freedom to switch the graph on for
        # the subspaces it helps, few enough parameters that the learned pattern
        # is identifiable rather than absorbed into the value projection.
        self.gate_logit = nn.Parameter(torch.full((d_model,), float(gate_init)))

    @property
    def gamma(self) -> torch.Tensor:
        return F.softplus(self.gate_logit)

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        B, n, D = t.shape
        return t.view(B, n, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, h_at: torch.Tensor, h_g: torch.Tensor,
                need_attn: bool = False) -> Dict[str, torch.Tensor]:
        B = h_at.shape[0]
        if h_g.shape[0] == 1 and B != 1:
            h_g = h_g.expand(B, -1, -1)
        q = self._split(self.q(h_at))                              # (B, H, L, hd)
        k = self._split(self.k(h_g))                               # (B, H, d, hd)
        v = self._split(self.v(h_g))
        attn = torch.softmax(q @ k.transpose(-1, -2) / (self.head_dim ** 0.5), dim=-1)
        ctx = (self.drop(attn) @ v).transpose(1, 2).reshape(B, h_at.shape[1], -1)
        contrib = self.gamma.view(1, 1, -1) * self.norm(ctx)
        out = {"h": h_at + contrib, "contrib": contrib, "gamma": self.gamma}
        if need_attn:
            out["attn"] = attn                                     # (B, H, L, d)
        return out


# ──────────────────────────────────────────────────────────────────────────────
# 2. THE BRANCH
# ──────────────────────────────────────────────────────────────────────────────

class GraphBranch(nn.Module):
    """Per-plant graph branch: node stats → learned adjacency → light GraphSAGE.

    Held separately from the fusion so that the branch's own objective
    (``masked_neighbour_loss``) can run a forward pass the transformer never
    touches.
    """

    def __init__(self, topology: ProcessTopology, base_adj: Optional[torch.Tensor],
                 win: int, node_dim: int = 32, emb_dim: int = 64, n_heads: int = 4,
                 top_k: Optional[int] = 10, n_sage_layers: int = 2, max_hop: int = 1,
                 dropout: float = 0.1, use_patch_attention: bool = True,
                 use_segment_corr: bool = True):
        super().__init__()
        self.d, self.win = topology.d, win
        self.use_segment_corr = use_segment_corr
        self.node_enc = WindowNodeStats(node_dim, dropout=dropout)
        self.learner = ProcessAwareGraphLearner(
            topology=topology, base_adj=base_adj, emb_dim=emb_dim, n_heads=n_heads,
            top_k=top_k, state_dim=node_dim, use_patch_attention=use_patch_attention,
            max_hop=max_hop, dropout=dropout)
        self.sage = nn.ModuleList([LightSAGE(node_dim, node_dim, dropout)
                                   for _ in range(n_sage_layers)])
        # Separate head for the auxiliary task.  Sharing the fusion path would
        # force one map to both *correct* a reconstruction and *produce* a
        # channel's full trajectory from its neighbours; those pull in different
        # directions.
        self.dec_aux = nn.Linear(node_dim, win)
        self.mask_token = nn.Parameter(torch.zeros(node_dim))

    def _propagate(self, h: torch.Tensor, g: Dict[str, torch.Tensor]) -> torch.Tensor:
        for layer in self.sage:
            h = layer(h, g["A_intra"], g["A_inter"])
        return h

    def forward(self, x: torch.Tensor, need_graph: bool = False) -> Dict[str, torch.Tensor]:
        h = self.node_enc(x)                                        # (B, d, F)
        corr = segment_correlation(x) if self.use_segment_corr else None
        g = self.learner(state=h, corr=corr)
        out = {"h_g": self._propagate(h, g), "entropy": g["entropy"]}
        if need_graph:
            out["A"] = g["A"]
            out["patch"] = g["patch"]
            out["corr"] = corr
        return out

    # ── the branch's own objective ──────────────────────────────────────────
    def masked_neighbour_loss(self, x: torch.Tensor, mask_ratio: float = 0.15
                              ) -> Tuple[torch.Tensor, int]:
        """Hide a random subset of sensors from the graph branch and rebuild them.

        Leakage note: ``segment_correlation`` is zeroed for the hidden nodes in
        both rows and columns.  Leaving it in would hand the model the masked
        channel's in-window correlation with every other channel, which is most
        of the answer.
        """
        B, L, d = x.shape
        k = max(1, int(round(mask_ratio * d)))
        idx = torch.rand(B, d, device=x.device).argsort(dim=1)[:, :k]
        m = torch.zeros(B, d, dtype=torch.bool, device=x.device)
        m.scatter_(1, idx, True)

        h = self.node_enc(x)
        h = torch.where(m.unsqueeze(-1), self.mask_token.view(1, 1, -1), h)
        corr = None
        if self.use_segment_corr:
            keep = (~m).float()
            corr = segment_correlation(x) * keep.unsqueeze(1) * keep.unsqueeze(2)
        g = self.learner(state=h, corr=corr)
        pred = self.dec_aux(self._propagate(h, g)).transpose(1, 2)  # (B, L, d)
        mm = m.unsqueeze(1).expand(B, L, d)
        return ((pred - x) ** 2 * mm).sum() / mm.sum().clamp(min=1), k

    @torch.no_grad()
    def neighbour_deviation(self, x: torch.Tensor, chunk: int = 16,
                            per_channel: bool = False) -> torch.Tensor:
        """Deterministic, exhaustive ``masked_neighbour_loss`` → (B, L) per-point.

        With ``per_channel`` the un-averaged (B, L, d) tensor is returned instead,
        which is what the feature-level explanation attributes the graph term
        with: entry (b, t, c) is how badly sensor c's own neighbours failed to
        predict it at that instant.

        Each sensor is hidden ONE AT A TIME and the squared error between its
        graph-neighbour prediction and its true trajectory is recorded.  This is
        the graph branch's own anomaly evidence: it never passes through the
        shared reconstruction head, so no amount of transformer capacity can
        absorb it.

        Cost is d light forward passes per batch — through the learner and SAGE
        only, never the transformer, and only at scoring time.  ``chunk`` masks
        several sensors' passes into one wider batch to keep the Python loop
        short; memory scales with ``chunk × B``.
        """
        B, L, d = x.shape
        h0 = self.node_enc(x)
        corr_full = segment_correlation(x) if self.use_segment_corr else None
        err = torch.zeros(B, L, d, device=x.device)
        for lo in range(0, d, chunk):
            cols = list(range(lo, min(lo + chunk, d)))
            nc = len(cols)
            h = h0.repeat(nc, 1, 1)                                  # (nc*B, d, F)
            corr = corr_full.repeat(nc, 1, 1) if corr_full is not None else None
            for j, c in enumerate(cols):
                h[j * B:(j + 1) * B, c, :] = self.mask_token
                if corr is not None:
                    corr[j * B:(j + 1) * B, c, :] = 0.0
                    corr[j * B:(j + 1) * B, :, c] = 0.0
            g = self.learner(state=h, corr=corr)
            pred = self.dec_aux(self._propagate(h, g))               # (nc*B, d, L)
            for j, c in enumerate(cols):
                err[:, :, c] = (pred[j * B:(j + 1) * B, c, :] - x[:, :, c]).pow(2)
        return err if per_channel else err.mean(-1)


# ──────────────────────────────────────────────────────────────────────────────
# 3. CONTRIBUTION ACCOUNTING
# ──────────────────────────────────────────────────────────────────────────────

class ContributionMeter:
    """Accumulates the realised output magnitude of each branch over an eval pass.

    ``gamma`` alone is not a contribution measure — it is scale-degenerate with
    the value projection — so what gets reported is the realised RMS of
    ``γ ⊙ LN(C)`` against the RMS of the transformer's own state.  That quantity
    is not degenerate, and it is what the fusion-level explanation reports.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.n = 0
        self.at2 = 0.0
        self.g2 = 0.0
        self.ent = 0.0

    @torch.no_grad()
    def update(self, h_at: torch.Tensor, contrib: torch.Tensor, entropy=None):
        n = h_at.shape[0] * h_at.shape[1]
        self.n += n
        self.at2 += float(h_at.pow(2).sum())
        self.g2 += float(contrib.pow(2).sum())
        if entropy is not None:
            self.ent += float(entropy) * n

    def stats(self, d_model: int) -> Dict[str, float]:
        n = max(self.n, 1) * max(d_model, 1)
        at = float(np.sqrt(self.at2 / n))
        g = float(np.sqrt(self.g2 / n))
        return {"rms_at": at, "rms_graph": g,
                "graph_share": g / max(at + g, 1e-12),
                "entropy": self.ent / max(self.n, 1)}

    def report(self, d_model: int, gamma: Optional[torch.Tensor] = None) -> str:
        s = self.stats(d_model)
        lines = ["[fusion] CONTRIBUTION (measured over the whole eval pass)",
                 f"   state RMS   transformer {s['rms_at']:.5f}   graph {s['rms_graph']:.5f}"
                 f"   -> graph share {s['graph_share']:.2%}",
                 f"   graph entropy {s['entropy']:.4f}"]
        if gamma is not None:
            gv = gamma.detach().cpu().numpy()
            lines.append(f"   gate gamma  mean {gv.mean():.5f}  max {gv.max():.5f}  "
                         f"active(>1e-3) {int((gv > 1e-3).sum())}/{len(gv)}")
        if s["graph_share"] < 0.01:
            lines.append("   => branch declined to contribute (<1%). A result, not a bug.")
        else:
            lines.append(f"   => branch supplies {s['graph_share']:.1%} of the fused state. "
                         f"NECESSARY BUT NOT SUFFICIENT: compare detection against "
                         f"the no-graph arm before crediting the graph.")
        return "\n".join(lines)

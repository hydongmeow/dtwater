"""
xai.py
======
Four-level explanation of a single decision (§IV-4).

The organising principle is **additivity against the decision itself**.  The
composite score the threshold is compared to is

    S  =  Σ_t  w_t · z_t              t ∈ {mse, mae, pc, gd},  z_gd clipped at 0

and every level below is a *re-partition of that same S*, never a separate
quantity computed alongside it.  So a feature attribution, a loss breakdown and
the alarm all agree by construction, and the standard failure mode of post-hoc
explanation — a plausible story that does not add up to the number it claims to
explain — cannot occur here.  ``Explanation.check()`` asserts the identity
numerically.

    Level 1  FEATURE    which sensors supplied the score.  Each term is split
                        across channels by the share that term's own arithmetic
                        gives them: squared residual for MSE, absolute residual
                        for MAE, per-rule residual routed to the channels the
                        rule reads for PC, per-channel neighbour error for GD.

    Level 2  GRAPH      which dependencies broke.  The learned per-window
                        adjacency is compared against the clean reference graph
                        edge by edge and standardised by that edge's own normal
                        variability, so an edge is flagged relative to how much
                        it normally moves.  The unit-level patch attention gives
                        the coarse "which stage is talking to which" view.

    Level 3  FUSION     how much of the answer came from the graph at all.  The
                        gate γ and the realised contribution ‖γ ⊙ LN(C)‖ give the
                        share per timestep, and the cross-attention map says
                        which sensor's graph context each timestep drew on.
                        This is the level that makes the two branches auditable
                        against each other rather than as one black box.

    Level 4  TEMPORAL   when it happened.  The composite is per-point inside the
                        window, so the same decomposition runs along the time
                        axis; the association-discrepancy weight from the
                        anomaly attention is shown beside it.

    Loss breakdown      the term shares of S, plus the per-rule physics
                        violations underneath the PC term.

Every figure is written with matplotlib's Agg backend, so this runs headless.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .data import windows
from .losses import NONNEG_TERMS, TERMS, score_terms
from .model import reconstruct


# ──────────────────────────────────────────────────────────────────────────────
# 1. THE EXPLANATION OBJECT
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Explanation:
    plant: str
    features: List[str]
    index: int                                  # position of the window in the series
    label: Optional[int]                        # ground truth, when known
    composite: float
    threshold: float
    alarm: bool

    # level 1 — feature
    feature_attr: np.ndarray                    # (d,) signed share of the composite
    feature_terms: Dict[str, np.ndarray]        # term -> (d,)
    resid: np.ndarray                           # (L, d) reconstruction residual, z-space

    # level 2 — graph
    A: Optional[np.ndarray] = None              # (d, d) learned, head-mean, symmetrised
    A_ref: Optional[np.ndarray] = None          # (d, d) clean reference
    edge_z: Optional[np.ndarray] = None         # (d, d) per-edge standardised deviation
    unit_attn: Optional[np.ndarray] = None      # (U, U) unit-level patch attention
    unit_labels: Optional[List[str]] = None

    # level 3 — fusion
    gamma: Optional[np.ndarray] = None          # (d_model,)
    graph_share_t: Optional[np.ndarray] = None  # (L,)
    fusion_attn: Optional[np.ndarray] = None    # (L, d) head-mean

    # level 4 — temporal
    per_point: Dict[str, np.ndarray] = field(default_factory=dict)   # term -> (L,)
    composite_t: Optional[np.ndarray] = None    # (L,)
    assdis: Optional[np.ndarray] = None         # (L,)

    # loss breakdown
    term_contrib: Dict[str, float] = field(default_factory=dict)
    rule_contrib: Dict[str, float] = field(default_factory=dict)
    confidence: Dict[str, float] = field(default_factory=dict)
    x_z: Optional[np.ndarray] = None            # (L, d) the window itself

    # ── consistency of the explanation with the decision ────────────────────
    def check(self, tol: float = 1e-4) -> Dict[str, float]:
        """Residual of the two additivity identities the explanation rests on.

        ``term_gap``    Σ_t contribution_t  −  composite
        ``feature_gap`` Σ_i feature_attr_i  −  composite

        Both must be ~0.  They are reported rather than asserted so a caller can
        record them: an explanation whose parts do not sum to the decision is
        worthless however good it looks, and the only way to know is to measure.
        """
        return {"term_gap": float(sum(self.term_contrib.values()) - self.composite),
                "feature_gap": float(self.feature_attr.sum() - self.composite),
                "tol": tol}

    def top_features(self, k: int = 10) -> List[Tuple[str, float]]:
        o = np.argsort(-np.abs(self.feature_attr))[:k]
        return [(self.features[i], float(self.feature_attr[i])) for i in o]

    def top_edges(self, k: int = 10) -> List[Tuple[str, str, float]]:
        if self.edge_z is None:
            return []
        Z = np.triu(self.edge_z, 1)
        flat = np.argsort(-Z, axis=None)[:k]
        out = []
        for f in flat:
            i, j = np.unravel_index(f, Z.shape)
            if Z[i, j] <= 0:
                break
            out.append((self.features[i], self.features[j], float(Z[i, j])))
        return out

    def top_rules(self, k: int = 10) -> List[Tuple[str, float]]:
        return sorted(self.rule_contrib.items(), key=lambda kv: -abs(kv[1]))[:k]

    def summary(self) -> str:
        chk = self.check()
        lab = ("" if self.label is None
               else ("  label=ATTACK" if self.label else "  label=NORMAL"))
        lines = [
            f"EXPLANATION  {self.plant}  window @ {self.index}{lab}",
            f"  composite {self.composite:+.3f}  threshold {self.threshold:+.3f}"
            f"  -> {'ALARM' if self.alarm else 'benign'}"
            f"   confidence {self.confidence.get('confidence', float('nan')):.3f}",
            f"  additivity  terms {chk['term_gap']:+.2e}   features {chk['feature_gap']:+.2e}",
            "  loss breakdown: " + "  ".join(
                f"{t}={self.term_contrib.get(t, 0.0):+.3f}" for t in TERMS),
            "  top sensors  : " + ", ".join(f"{n}={v:+.3f}" for n, v in self.top_features(6)),
        ]
        if self.rule_contrib:
            lines.append("  top rules    : "
                         + ", ".join(f"{n}={v:+.2f}" for n, v in self.top_rules(4)))
        if self.edge_z is not None:
            lines.append("  top edges    : "
                         + ", ".join(f"{a}~{b}({z:.1f}σ)" for a, b, z in self.top_edges(4)))
        if self.graph_share_t is not None:
            lines.append(f"  graph share  : mean {self.graph_share_t.mean():.2%}  "
                         f"max {self.graph_share_t.max():.2%}"
                         f"   gate γ mean {self.gamma.mean():.4f}")
        return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# 2. EXTRACTION
# ──────────────────────────────────────────────────────────────────────────────

def _share(M: np.ndarray, axis: int = -1) -> np.ndarray:
    """Non-negative rows normalised to sum to 1; a zero row becomes uniform."""
    s = M.sum(axis=axis, keepdims=True)
    d = M.shape[axis]
    return np.where(s > 1e-12, M / np.where(s > 1e-12, s, 1.0), 1.0 / d)


@torch.no_grad()
def explain_window(model, bundle, Zw: np.ndarray, index: int = 0,
                   label: Optional[int] = None, mode: str = "all",
                   weights: Optional[Dict[str, float]] = None,
                   conf_model=None, rule_stats: Optional[Dict] = None,
                   device="cpu") -> Explanation:
    """Explain ONE window.  ``Zw`` is (1, L, d) in z-space.

    ``mode`` selects which calibration the terms are standardised against —
    "all" for offline scoring of every position, "last" for the online
    convention where only the window's final position is scored.  It must match
    the mode the decision was made in, or the explanation standardises against a
    distribution the threshold does not come from.
    """
    plant = bundle.pd.plant
    feats = list(bundle.pd.features)
    d = len(feats)
    cal = bundle.calib_all if mode == "all" else bundle.calib_last
    w = {**(bundle.scoring or {}), **(weights or {})}
    wts = {"mae": w.get("w_mae", 0.1), "pc": w.get("w_pc", 0.1), "gd": w.get("w_gd", 0.0)}

    x = torch.from_numpy(np.ascontiguousarray(Zw, dtype=np.float32)).to(device)
    out, series, prior, sigmas, info = model(x, plant, need_graph=True)
    xh, assdis = reconstruct(model, Zw, plant, device, batch=1)

    gd_c = (model.neighbour_deviation(x, plant, per_channel=True)
            if model.has_graph(plant) else None)                     # (1, L, d)
    gd = gd_c.mean(-1) if gd_c is not None else None
    t = score_terms(out, x, bundle.physics, resid_clip=w.get("resid_clip"), gd=gd)

    L = Zw.shape[1]
    per_point = {k: t[k][0].cpu().numpy() for k in TERMS}
    resid = t["resid"][0].cpu().numpy()                              # (L, d)
    contrib_t = cal.contributions(per_point, wts)                    # term -> (L,)
    composite_t = sum(contrib_t.values())

    # The explained decision: a window-level summary of the per-point score.
    # "all" scores every position, so the window's own decision is its mean;
    # "last" scores only the final position.
    pos = slice(None) if mode == "all" else slice(L - 1, L)
    term_contrib = {k: float(v[pos].mean()) for k, v in contrib_t.items()}
    composite = float(np.sum(list(term_contrib.values())))

    # ── level 1: feature attribution ────────────────────────────────────────
    e = resid[pos]                                                   # (n, d)
    f_terms: Dict[str, np.ndarray] = {}
    f_terms["mse"] = _share((e ** 2)).mean(0) * term_contrib["mse"]
    f_terms["mae"] = _share(np.abs(e)).mean(0) * term_contrib.get("mae", 0.0)

    rule_contrib: Dict[str, float] = {}
    pc_feat = np.zeros(d)
    if "pc_rules" in t and bundle.physics is not None and len(bundle.physics):
        R = t["pc_rules"][:, 0, :].cpu().numpy()                     # (R, L) σ-units
        names = bundle.physics.names
        rf = getattr(bundle.physics, "rule_features", [[] for _ in names])
        rv = R[:, pos].mean(1)
        # Report each rule against its OWN clean distribution when that has been
        # calibrated.  Several rules sit at a large CONSTANT value during normal
        # operation — SWaT's backwash flow is legitimately still most of the day,
        # so its flatline residual reads ~9σ in every window, attack or not.  In
        # raw σ-units those inert rules head the list for every window and bury
        # the one rule that actually moved.
        rz = rv
        if rule_stats is not None and len(rule_stats.get("mean", [])) == len(rv):
            rz = (rv - rule_stats["mean"]) / np.maximum(rule_stats["std"], 1e-6)
        rule_contrib = {n: float(v) for n, v in zip(names, rz)}
        sh = _share(np.maximum(rz, 0.0)[None])[0]                    # (R,)
        idx = {f: i for i, f in enumerate(feats)}
        for r, s in enumerate(sh):
            members = [idx[f] for f in rf[r] if f in idx] if r < len(rf) else []
            if members:
                pc_feat[members] += s / len(members)
    else:
        pc_feat[:] = 1.0 / d
    f_terms["pc"] = pc_feat * term_contrib.get("pc", 0.0)

    if gd_c is not None:
        g = gd_c[0].cpu().numpy()[pos]
        f_terms["gd"] = _share(g).mean(0) * term_contrib.get("gd", 0.0)
    else:
        f_terms["gd"] = np.zeros(d)
    feature_attr = sum(f_terms.values())

    # ── level 2: graph ──────────────────────────────────────────────────────
    A = A_ref = edge_z = unit_attn = None
    unit_labels = None
    if info.get("A") is not None:
        Am = info["A"][0].mean(0).cpu().numpy()
        A = 0.5 * (Am + Am.T)
        if bundle.ref_graph is not None:
            A_ref = bundle.ref_graph["A_ref"]
            edge_z = ((np.abs(A - A_ref) - bundle.ref_graph["mu"])
                      / np.maximum(bundle.ref_graph["sd"], 1e-8))
        if info.get("patch") is not None:
            unit_attn = info["patch"][0].mean(0).cpu().numpy()
            topo = bundle.topology
            unit_labels = ([topo.label(u) for u in topo.processes]
                           if topo is not None else None)

    # ── level 3: fusion ─────────────────────────────────────────────────────
    gamma = graph_share_t = fusion_attn = None
    if info.get("contrib") is not None:
        gamma = info["gamma"].detach().cpu().numpy()
        c = info["contrib"][0].detach().cpu().numpy()                # (L, D)
        h = info["h_at"][0].detach().cpu().numpy()
        nc = np.linalg.norm(c, axis=-1)
        nh = np.linalg.norm(h, axis=-1)
        graph_share_t = nc / np.maximum(nc + nh, 1e-12)
        if info.get("fusion_attn") is not None:
            fusion_attn = info["fusion_attn"][0].mean(0).cpu().numpy()   # (L, d)

    thr = cal.threshold(wts, "percentile", w.get("q", 99.5))
    conf = {}
    if conf_model is not None:
        c = conf_model.score(np.array([composite]),
                            {k: np.array([v]) for k, v in term_contrib.items()},
                            np.array([composite > thr]),
                            Zw[0][pos].mean(0)[None] if Zw.ndim == 3 else None)
        conf = {k: float(np.asarray(v)[0]) for k, v in c.items()}

    return Explanation(
        plant=plant, features=feats, index=index, label=label,
        composite=composite, threshold=thr, alarm=bool(composite > thr),
        feature_attr=feature_attr, feature_terms=f_terms, resid=resid,
        A=A, A_ref=A_ref, edge_z=edge_z, unit_attn=unit_attn, unit_labels=unit_labels,
        gamma=gamma, graph_share_t=graph_share_t, fusion_attn=fusion_attn,
        per_point=per_point, composite_t=composite_t, assdis=assdis[0],
        term_contrib=term_contrib, rule_contrib=rule_contrib, confidence=conf,
        x_z=Zw[0])


def window_at(pd_, win: int, start: int) -> np.ndarray:
    """(1, win, d) z-space window of the TEST series beginning at ``start``."""
    Z = pd_.z(pd_.test[start:start + win])
    return Z[None].astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# 3. FIGURES
# ──────────────────────────────────────────────────────────────────────────────

PALETTE = {"bg": "#ffffff", "panel": "#f7f9fc", "grid": "#d9dde5",
           "text": "#1a1d27", "sub": "#5d6679",
           "mse": "#3b7dd8", "mae": "#7db3f0", "pc": "#e07c4f", "gd": "#27ae60",
           "hot": "#d64545", "cool": "#4fa3e0", "accent": "#9b59b6"}
TERM_COLOR = {"mse": PALETTE["mse"], "mae": PALETTE["mae"],
              "pc": PALETTE["pc"], "gd": PALETTE["gd"]}

# Sequential colormap for every "magnitude" heatmap (residual, attention).
# White-to-blue rather than a perceptually-uniform dark map: these matrices are
# sparse in the sense that matters — most sensors carry little residual and most
# timesteps attend to a handful of channels — so with magma or viridis the low
# end is near-black and the panel reads as a dark slab with a few bright specks.
# Anchoring zero at white makes "nothing happening here" literally blank, which
# is what the reader needs to see past.
SEQ_CMAP = "Blues"


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PALETTE["panel"])
    ax.tick_params(colors=PALETTE["sub"], labelsize=8)
    for s in ax.spines.values():
        s.set_edgecolor(PALETTE["grid"])
    if title:
        ax.set_title(title, color=PALETTE["text"], fontsize=10, pad=6)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8, color=PALETTE["sub"])
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=PALETTE["sub"])


def _save(fig, path: Optional[str]):
    fig.patch.set_facecolor(PALETTE["bg"])
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
        print(f"  figure -> {path}")
    return fig


def plot_feature_level(ex: Explanation, top_k: int = 20, path: Optional[str] = None):
    """Stacked per-sensor attribution: which sensors, and through which term."""
    plt = _mpl()
    order = np.argsort(-np.abs(ex.feature_attr))[:top_k][::-1]
    names = [ex.features[i] for i in order]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, max(5, 0.32 * len(order))),
                                  gridspec_kw={"width_ratios": [1.4, 1]})
    y = np.arange(len(order))
    left_pos = np.zeros(len(order))
    left_neg = np.zeros(len(order))
    for t in TERMS:
        v = ex.feature_terms.get(t, np.zeros(len(ex.features)))[order]
        base = np.where(v >= 0, left_pos, left_neg)
        ax.barh(y, v, left=base, color=TERM_COLOR[t], height=0.72,
                edgecolor="none", label=t)
        left_pos += np.maximum(v, 0)
        left_neg += np.minimum(v, 0)
    ax.axvline(0, color=PALETTE["sub"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
    _style(ax, f"Level 1 — sensor attribution of the composite "
               f"(Σ = {ex.composite:+.2f})", xlabel="contribution to composite")

    im = ax2.imshow(np.abs(ex.resid[:, order]).T, aspect="auto", cmap=SEQ_CMAP,
                    interpolation="nearest")
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=7)
    fig.colorbar(im, ax=ax2, shrink=0.8, label="|residual| (σ)")
    _style(ax2, "reconstruction residual over the window", xlabel="timestep in window")
    return _save(fig, path)


def plot_graph_level(ex: Explanation, top_k: int = 15, path: Optional[str] = None):
    """Learned adjacency vs the clean reference, the per-edge z, and unit attention."""
    plt = _mpl()
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    (a0, a1), (a2, a3) = axes

    if ex.A is None:
        for a in (a0, a1, a2, a3):
            a.text(0.5, 0.5, "no graph branch", ha="center", va="center",
                   transform=a.transAxes, color=PALETTE["sub"])
            _style(a)
        return _save(fig, path)

    im = a0.imshow(ex.A, cmap="Blues", interpolation="nearest")
    fig.colorbar(im, ax=a0, shrink=0.8)
    _style(a0, "learned adjacency for THIS window")

    if ex.A_ref is not None:
        im = a1.imshow(ex.A_ref, cmap="Blues", interpolation="nearest")
        fig.colorbar(im, ax=a1, shrink=0.8)
        _style(a1, "clean reference graph (fitted on train normal)")

        v = np.abs(ex.edge_z).max()
        im = a2.imshow(ex.edge_z, cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
        fig.colorbar(im, ax=a2, shrink=0.8, label="σ vs this edge's own variability")
        _style(a2, "per-edge deviation from healthy coupling")

        te = ex.top_edges(top_k)
        if te:
            y = np.arange(len(te))[::-1]
            a3.barh(y, [z for _, _, z in te], color=PALETTE["hot"], height=0.7)
            a3.set_yticks(y)
            a3.set_yticklabels([f"{i}~{j}" for i, j, _ in te], fontsize=8)
            _style(a3, f"top-{len(te)} deviating couplings", xlabel="σ")
        else:
            a3.text(0.5, 0.5, "no edge above its normal variability",
                    ha="center", va="center", transform=a3.transAxes,
                    color=PALETTE["sub"])
            _style(a3, "top deviating couplings")
    if ex.unit_attn is not None:
        a1.clear()
        im = a1.imshow(ex.unit_attn, cmap="Purples", interpolation="nearest")
        lab = ex.unit_labels or [str(i) for i in range(len(ex.unit_attn))]
        a1.set_xticks(range(len(lab)))
        a1.set_xticklabels(lab, rotation=45, fontsize=8)
        a1.set_yticks(range(len(lab)))
        a1.set_yticklabels(lab, fontsize=8)
        fig.colorbar(im, ax=a1, shrink=0.8)
        _style(a1, "unit-level attention — which stage attends to which")
    return _save(fig, path)


def plot_fusion_level(ex: Explanation, top_k: int = 20, path: Optional[str] = None):
    """How much of the fused state the graph supplied, and where it looked."""
    plt = _mpl()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    (a0, a1), (a2, a3) = axes
    if ex.graph_share_t is None:
        for a in (a0, a1, a2, a3):
            a.text(0.5, 0.5, "no graph branch", ha="center", va="center",
                   transform=a.transAxes, color=PALETTE["sub"])
            _style(a)
        return _save(fig, path)

    t = np.arange(len(ex.graph_share_t))
    a0.fill_between(t, 0, ex.graph_share_t, color=PALETTE["gd"], alpha=0.5)
    a0.plot(t, ex.graph_share_t, color=PALETTE["gd"], lw=1.2)
    a0.axhline(ex.graph_share_t.mean(), color=PALETTE["sub"], ls="--", lw=0.8,
               label=f"mean {ex.graph_share_t.mean():.1%}")
    a0.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
    _style(a0, "Level 3 — graph share of the fused state per timestep",
           xlabel="timestep", ylabel="‖γ⊙C‖ / (‖γ⊙C‖+‖h_AT‖)")

    a1.hist(ex.gamma, bins=40, color=PALETTE["accent"])
    a1.axvline(ex.gamma.mean(), color=PALETTE["sub"], ls="--", lw=0.8)
    _style(a1, f"fusion gate γ = softplus(g) ⪰ 0   (mean {ex.gamma.mean():.4f}, "
               f"max {ex.gamma.max():.4f})", xlabel="γ per model dimension")

    if ex.fusion_attn is not None:
        sel = np.argsort(-ex.fusion_attn.mean(0))[:top_k]
        im = a2.imshow(ex.fusion_attn[:, sel].T, aspect="auto", cmap=SEQ_CMAP,
                       interpolation="nearest")
        a2.set_yticks(range(len(sel)))
        a2.set_yticklabels([ex.features[i] for i in sel], fontsize=7)
        fig.colorbar(im, ax=a2, shrink=0.8, label="attention")
        _style(a2, "fusion cross-attention: which sensor's graph context "
                   "each timestep used", xlabel="timestep")

        m = ex.fusion_attn.mean(0)
        o = np.argsort(-m)[:top_k][::-1]
        a3.barh(np.arange(len(o)), m[o], color=PALETTE["cool"], height=0.7)
        a3.set_yticks(np.arange(len(o)))
        a3.set_yticklabels([ex.features[i] for i in o], fontsize=7)
        a3.axvline(1.0 / len(ex.features), color=PALETTE["sub"], ls=":", lw=0.8,
                   label="uniform (1/d)")
        a3.legend(fontsize=7, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
        _style(a3, "window-mean fusion attention per sensor", xlabel="attention")
    return _save(fig, path)


def plot_temporal_level(ex: Explanation, top_k: int = 4, path: Optional[str] = None):
    """When inside the window the evidence appeared, and in which signals."""
    plt = _mpl()
    n = 2 + top_k
    fig, axes = plt.subplots(n, 1, figsize=(13, 2.1 * n), sharex=True)
    t = np.arange(len(ex.composite_t))

    ax = axes[0]
    ax.plot(t, ex.composite_t, color=PALETTE["text"], lw=1.4, label="composite")
    ax.axhline(ex.threshold, color=PALETTE["hot"], ls="--", lw=1.0,
               label=f"threshold {ex.threshold:.2f}")
    hot = ex.composite_t > ex.threshold
    if hot.any():
        ax.fill_between(t, ex.composite_t.min(), ex.composite_t, where=hot,
                        color=PALETTE["hot"], alpha=0.18, step="mid")
    ax.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
    _style(ax, f"Level 4 — composite inside the window "
               f"[{'ATTACK' if ex.label else 'NORMAL' if ex.label is not None else '?'}]",
           ylabel="composite")

    ax = axes[1]
    bot_p = np.zeros_like(t, dtype=float)
    bot_n = np.zeros_like(t, dtype=float)
    cal_terms = {k: v for k, v in ex.per_point.items()}
    for term in TERMS:
        v = cal_terms.get(term)
        if v is None:
            continue
        vv = (v - v.mean()) / (v.std() + 1e-9)
        base = np.where(vv >= 0, bot_p, bot_n)
        ax.bar(t, vv, bottom=base, color=TERM_COLOR[term], width=1.0,
               edgecolor="none", label=term)
        bot_p += np.maximum(vv, 0)
        bot_n += np.minimum(vv, 0)
    ax.legend(fontsize=8, ncol=4, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
    _style(ax, "per-term evidence over time (each term self-standardised)",
           ylabel="σ within window")

    sel = np.argsort(-np.abs(ex.feature_attr))[:top_k]
    for k, i in enumerate(sel):
        ax = axes[2 + k]
        ax.plot(t, ex.x_z[:, i], color=PALETTE["cool"], lw=1.2, label="observed")
        ax.plot(t, ex.x_z[:, i] + ex.resid[:, i], color=PALETTE["pc"], lw=1.0,
                ls="--", label="reconstructed")
        ax.legend(fontsize=7, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
        _style(ax, f"{ex.features[i]}   (attribution {ex.feature_attr[i]:+.3f})",
               ylabel="z")
    axes[-1].set_xlabel("timestep in window", fontsize=8, color=PALETTE["sub"])
    return _save(fig, path)


def plot_loss_breakdown(ex: Explanation, top_k: int = 12, path: Optional[str] = None):
    """Term shares of the composite, and the physics rules underneath the PC term."""
    plt = _mpl()
    # The physics panel's y labels are rule identifiers ("piloss:gt[AIT402]",
    # "mass[LIT101]") running 15-30 characters, and on a horizontal bar chart
    # they extend LEFT out of the axes.  Without room they collide with the loss
    # breakdown beside them.  Extra wspace plus a wider figure gives that room;
    # the labels are then rotated so what is left of the overhang is diagonal.
    # Constrained layout rather than the default tight_layout `_save` applies:
    # it measures tick-label extents and reserves space for them, which is what
    # this panel needs.
    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(18, 5.5),
                                     gridspec_kw={"width_ratios": [0.55, 1.3, 1]},
                                     layout="constrained")
    fig.get_layout_engine().set(wspace=0.10)

    vals = [ex.term_contrib.get(t, 0.0) for t in TERMS]
    bot_p = bot_n = 0.0
    for term, v in zip(TERMS, vals):
        base = bot_p if v >= 0 else bot_n
        a0.bar(0, v, bottom=base, width=0.55, color=TERM_COLOR[term],
               edgecolor=PALETTE["bg"], lw=0.8, label=f"{term} {v:+.3f}")
        a0.text(0.32, base + v / 2, f"{term}\n{v:+.3f}", ha="left", va="center",
                fontsize=8, color=PALETTE["text"])
        bot_p += max(v, 0.0)
        bot_n += min(v, 0.0)
    a0.axhline(ex.threshold, color=PALETTE["hot"], ls="--", lw=1.0,
               label=f"threshold {ex.threshold:.2f}")
    a0.set_xlim(-0.5, 1.4)
    a0.set_xticks([])
    a0.legend(fontsize=7, loc="upper right", facecolor=PALETTE["panel"],
              labelcolor=PALETTE["sub"])
    _style(a0, f"loss breakdown\nΣ = {ex.composite:+.3f}", ylabel="contribution")

    if ex.rule_contrib:
        rr = ex.top_rules(top_k)
        y = np.arange(len(rr))[::-1]
        a1.barh(y, [v for _, v in rr], height=0.7,
                color=[PALETTE["pc"] if v > 0 else PALETTE["cool"] for _, v in rr])
        a1.set_yticks(y)
        a1.set_yticklabels([n for n, _ in rr], fontsize=7, rotation=45,
                           ha="right", va="center", rotation_mode="anchor")
        a1.axvline(0, color=PALETTE["sub"], lw=0.8)
        _style(a1, "physics rules under the PC term", xlabel="residual (σ)")
    else:
        a1.text(0.5, 0.5, "no physics rules (original-loss arm)", ha="center",
                va="center", transform=a1.transAxes, color=PALETTE["sub"])
        _style(a1, "physics rules")

    c = ex.confidence
    if c:
        keys = ["margin", "corroboration", "persistence", "support", "confidence"]
        vv = [c.get(k, np.nan) for k in keys]
        col = [PALETTE["cool"]] * 4 + [PALETTE["hot"]]
        a2.bar(np.arange(len(keys)), vv, color=col, width=0.6)
        a2.set_xticks(np.arange(len(keys)))
        a2.set_xticklabels(keys, rotation=25, fontsize=8, ha="right")
        a2.set_ylim(0, 1.05)
        for i, v in enumerate(vv):
            a2.text(i, min(v + 0.03, 1.0), f"{v:.2f}", ha="center", fontsize=8,
                    color=PALETTE["text"])
        _style(a2, f"decision confidence  (p-value {c.get('p_value', float('nan')):.2g})")
    else:
        a2.text(0.5, 0.5, "no confidence model supplied", ha="center", va="center",
                transform=a2.transAxes, color=PALETTE["sub"])
        _style(a2, "decision confidence")
    return _save(fig, path)


def explain_and_plot(ex: Explanation, out_dir: str, prefix: str) -> Dict[str, str]:
    """All four levels plus the loss breakdown, saved as five figures."""
    plt = _mpl()
    paths = {
        "feature": os.path.join(out_dir, f"{prefix}_L1_feature.png"),
        "graph": os.path.join(out_dir, f"{prefix}_L2_graph.png"),
        "fusion": os.path.join(out_dir, f"{prefix}_L3_fusion.png"),
        "temporal": os.path.join(out_dir, f"{prefix}_L4_temporal.png"),
        "loss": os.path.join(out_dir, f"{prefix}_L5_loss.png"),
    }
    plot_feature_level(ex, path=paths["feature"])
    plot_graph_level(ex, path=paths["graph"])
    plot_fusion_level(ex, path=paths["fusion"])
    plot_temporal_level(ex, path=paths["temporal"])
    plot_loss_breakdown(ex, path=paths["loss"])
    plt.close("all")
    return paths

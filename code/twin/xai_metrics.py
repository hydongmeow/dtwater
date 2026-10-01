"""
xai_metrics.py
==============
Quantitative evaluation of the explanations (§IV-4).

A figure is not evidence that an explanation is right.  Three properties are
measured here, following the critical-review literature on XAI evaluation
(Deck et al. 2024; Miró-Nicolau et al. 2025; Schäfer et al. 2024):

``fidelity``     Does the explanation reflect what the model actually uses?
                 Measured by ablation: mask the channels the explanation ranks
                 highest, re-score, and see how far the composite falls.  A
                 faithful ranking collapses the score quickly; an unfaithful one
                 behaves like a random ranking.  Reported as
                 *comprehensiveness* (drop when the top-k are removed),
                 *sufficiency* (drop when only the top-k are kept — small is
                 good), and the gain of each over a random ranking, which is the
                 number that actually means something: comprehensiveness alone
                 is inflated by how concentrated the score is, and a plant where
                 any 5 of 45 channels carry most of the variance gives a high
                 value to any ranking at all.

``stability``    Do nearly identical inputs get nearly identical explanations?
                 Two views: a local Lipschitz estimate under small input
                 perturbations, and the rank agreement between an anchor window
                 and its nearest real neighbours.  The first catches an
                 explanation that is numerically fragile; the second catches one
                 that is fragile in the way an operator would actually notice —
                 two similar process states blamed on different sensors.

``consistency``  Do independently trained models explain the same window the
                 same way?  Mean pairwise rank correlation of the attributions
                 across seeds.  Low consistency does not necessarily mean the
                 explanations are wrong — several channels may carry genuinely
                 redundant evidence — but it bounds how much weight a single
                 run's explanation can carry in an incident report, and it is
                 not measurable at all without the multi-seed protocol the
                 ablation already requires.

Masking convention
------------------
A channel is masked by setting it to 0 in z-space, i.e. to its training mean.
This is the least-information substitution available without a generative model
of the plant, and it is applied to the *input*, so the physics residual and the
graph term respond to it exactly as they would to a real reading at that value.
Masking the score's inputs instead would measure the arithmetic of the composite
rather than the behaviour of the model.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .losses import TERMS, score_terms
from .model import reconstruct


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman ρ without scipy, NaN-safe for constant inputs."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 2:
        return float("nan")
    ra, rb = _rank(a), _rank(b)
    sa, sb = ra.std(), rb.std()
    if sa < 1e-12 or sb < 1e-12:
        return float("nan")
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb))


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    s = x[order]
    i = 0
    ranks = np.arange(1, len(x) + 1, dtype=np.float64)
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    r[order] = ranks
    return r


@torch.no_grad()
def composite_batch(model, bundle, Zw: np.ndarray, mode: str = "all",
                    weights: Optional[Dict[str, float]] = None,
                    device="cpu", batch: int = 64,
                    with_graph: bool = True) -> np.ndarray:
    """Window-level composite for a batch of windows — the same arithmetic the
    threshold sees, so an ablation curve is measured on the decision itself.

    ``with_graph=False`` drops the graph term, which costs d light forward passes
    per batch.  Used only where the term is known to be zero (no branch, or
    w_gd = 0), never as a speed-up that would silently change the quantity.
    """
    plant = bundle.pd.plant
    cal = bundle.calib_all if mode == "all" else bundle.calib_last
    w = {**(bundle.scoring or {}), **(weights or {})}
    wts = {"mae": w.get("w_mae", 0.1), "pc": w.get("w_pc", 0.1), "gd": w.get("w_gd", 0.0)}
    use_gd = with_graph and model.has_graph(plant) and wts["gd"] > 0

    Zw = np.ascontiguousarray(Zw, dtype=np.float32)
    out = []
    for i in range(0, len(Zw), batch):
        chunk = Zw[i:i + batch]
        xh, _ = reconstruct(model, chunk, plant, device, batch=len(chunk))
        x = torch.from_numpy(chunk).to(device)
        gd = (model.neighbour_deviation(x, plant) if use_gd else None)
        t = score_terms(torch.from_numpy(xh).to(device), x, bundle.physics,
                        resid_clip=w.get("resid_clip"), gd=gd)
        per = {k: t[k].cpu().numpy() for k in TERMS}                 # (b, L)
        if mode == "last":
            per = {k: v[:, -1:] for k, v in per.items()}
        flat = {k: v.reshape(-1) for k, v in per.items()}
        c = cal.composite(flat, wts).reshape(len(chunk), -1).mean(1)
        out.append(c)
    return np.concatenate(out)


def mask_channels(Zw: np.ndarray, channels: Sequence[int],
                  reference: Optional[np.ndarray] = None) -> np.ndarray:
    """Copy of ``Zw`` with the given channels replaced.

    With ``reference`` (a real clean window of the same shape) the channels are
    taken from it; otherwise they are set to the training mean, z = 0.

    **Prefer a reference.** Setting a channel to its training mean produces a
    state no plant ever occupies: a flow at its average while the valve driving
    it is reported shut, a level at its mean while its inflow says it should be
    rising. For a *physics-informed* detector that is not a neutral erasure —
    it manufactures a violation, so the score goes UP when evidence is removed
    and the deletion curve inverts. Measured on the composite-loss arm,
    zero-masking gives a comprehensiveness of −0.045: masking the most important
    sensors made the window look *more* anomalous. Substituting from a real
    clean window keeps the substituted state physically consistent, because it
    is one the plant actually produced.
    """
    Z = Zw.copy()
    if len(channels):
        idx = list(channels)
        Z[..., idx] = 0.0 if reference is None else reference[..., idx]
    return Z


# ──────────────────────────────────────────────────────────────────────────────
# 1. FIDELITY
# ──────────────────────────────────────────────────────────────────────────────

def fidelity_curve(model, bundle, Zw: np.ndarray, ranking: Sequence[int],
                   ks: Sequence[int], mode: str = "all", device="cpu",
                   weights: Optional[Dict[str, float]] = None,
                   reference: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Deletion and insertion curves for one window under one channel ranking.

    ``deletion``  the top-k channels are replaced by ``reference`` (a real clean
                  window); the score should FALL, and fast, if the ranking is
                  faithful.
    ``insertion`` everything *except* the top-k is replaced; the score should
                  RISE toward the original, and fast.

    With a reference window both directions stay on the plant's own manifold, so
    the curve measures where the evidence lives rather than how much synthetic
    physics violation each substitution manufactures.

    All 2·|ks|+2 variants are scored in ONE batch, so a curve costs a single
    forward pass over a small batch rather than one pass per k.
    """
    d = Zw.shape[-1]
    variants = [Zw[0]]
    for k in ks:                                      # deletion: drop the top-k
        variants.append(mask_channels(Zw, ranking[:k], reference)[0])
    for k in ks:                                      # insertion: keep only top-k
        keep = set(int(c) for c in ranking[:k])
        drop = [i for i in range(d) if i not in keep]
        variants.append(mask_channels(Zw, drop, reference)[0])
    variants.append(mask_channels(Zw, range(d), reference)[0])   # the reference itself
    S = composite_batch(model, bundle, np.stack(variants), mode, weights, device,
                        batch=len(variants))
    n = len(ks)
    return {"base": float(S[0]), "deletion": S[1:1 + n],
            "insertion": S[1 + n:1 + 2 * n], "floor": float(S[-1]),
            "ks": np.asarray(ks)}


def clean_reference_windows(bundle, win: int, n: int, seed: int = 0) -> np.ndarray:
    """``n`` real windows drawn from the HELD-OUT NORMAL split.

    Real data, so every substitution the fidelity test makes lands on a state the
    plant actually produced.  Held-out rather than training data so the reference
    is not something the model has memorised.
    """
    from .data import windows
    Zw = windows(bundle.pd.z(bundle.pd.holdout), win)
    if len(Zw) == 0:
        return np.zeros((n, win, bundle.pd.d), dtype=np.float32)
    idx = np.random.default_rng(seed).choice(len(Zw), size=n,
                                             replace=len(Zw) < n)
    return Zw[idx]


def fidelity(model, bundle, Zw_list: Sequence[np.ndarray],
             attributions: Sequence[np.ndarray], ks: Optional[Sequence[int]] = None,
             mode: str = "all", device="cpu", seed: int = 0,
             weights: Optional[Dict[str, float]] = None,
             references: Optional[Sequence[np.ndarray]] = None) -> Dict[str, float]:
    """Comprehensiveness / sufficiency against a random-ranking control.

    ``comprehensiveness`` = mean_k [ S(x) − S(x with top-k masked) ] / |S(x)|
        How much of the decision the highlighted channels were carrying.  Large
        is good.

    ``sufficiency``       = mean_k [ S(x) − S(only top-k kept) ] / |S(x)|
        How much is LOST when everything except the highlighted channels is
        removed.  Small is good: it means the highlighted set was enough.

    Both are reported beside the same statistic computed on a random ranking,
    and the *gain* is the headline.  Without the control these numbers mostly
    measure how concentrated the plant's variance is, not how good the
    explanation is.
    """
    d = Zw_list[0].shape[-1]
    ks = list(ks or [1, 2, 3, 5, 8, 12, max(16, d // 3)])
    ks = [k for k in ks if 0 < k < d]
    rng = np.random.default_rng(seed)
    if references is None:
        references = clean_reference_windows(bundle, Zw_list[0].shape[1],
                                             len(Zw_list), seed)
    acc = {"comp": [], "suff": [], "comp_rand": [], "suff_rand": [],
           "del_curve": [], "del_curve_rand": [], "ins_curve": [], "ins_curve_rand": []}
    for Zw, attr, ref in zip(Zw_list, attributions, references):
        ref = np.asarray(ref, dtype=np.float32)[None] if ref.ndim == 2 else ref
        base_rank = np.argsort(-np.asarray(attr))
        rand_rank = rng.permutation(d)
        c_attr = fidelity_curve(model, bundle, Zw, base_rank, ks, mode, device,
                                weights, ref)
        c_rand = fidelity_curve(model, bundle, Zw, rand_rank, ks, mode, device,
                                weights, ref)
        # Normalise by the SPAN the substitution can cover — from the window's
        # own score down to the clean reference's — rather than by the score
        # itself.  A ratio to the raw score is not comparable across windows when
        # the composite is bounded: a window at 2.4 out of a maximum 2.6 simply
        # has less room to fall than one at 1.2, and dividing by 2.4 reports that
        # as a worse explanation.
        den = max(abs(c_attr["base"] - c_attr["floor"]), 1e-6)
        acc["comp"].append(float(np.mean(c_attr["base"] - c_attr["deletion"]) / den))
        acc["suff"].append(float(np.mean(c_attr["base"] - c_attr["insertion"]) / den))
        acc["comp_rand"].append(float(np.mean(c_rand["base"] - c_rand["deletion"]) / den))
        acc["suff_rand"].append(float(np.mean(c_rand["base"] - c_rand["insertion"]) / den))
        acc["del_curve"].append((c_attr["base"] - c_attr["deletion"]) / den)
        acc["del_curve_rand"].append((c_rand["base"] - c_rand["deletion"]) / den)
        acc["ins_curve"].append((c_attr["insertion"] - c_attr["floor"]) / den)
        acc["ins_curve_rand"].append((c_rand["insertion"] - c_rand["floor"]) / den)
    out = {k: float(np.mean(v)) for k, v in acc.items() if not k.endswith("curve")}
    out["comprehensiveness_gain"] = out["comp"] - out["comp_rand"]
    out["sufficiency_gain"] = out["suff_rand"] - out["suff"]      # smaller suff is better
    out["n"] = len(Zw_list)
    out["ks"] = ks
    for key in ("del_curve", "del_curve_rand", "ins_curve", "ins_curve_rand"):
        out[{"del_curve": "deletion_curve",
             "del_curve_rand": "deletion_curve_random",
             "ins_curve": "insertion_curve",
             "ins_curve_rand": "insertion_curve_random"}[key]] = \
            np.mean(np.stack(acc[key]), axis=0).tolist()
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 2. STABILITY
# ──────────────────────────────────────────────────────────────────────────────

def local_lipschitz(explain_fn: Callable[[np.ndarray], np.ndarray], Zw: np.ndarray,
                    n_probe: int = 8, eps: float = 0.05, seed: int = 0) -> float:
    """max ‖e(x′) − e(x)‖₂ / ‖x′ − x‖₂ over small random perturbations of x.

    ``eps`` is in z-units, so 0.05 is a twentieth of a standard deviation — well
    inside sensor noise, i.e. a perturbation no operator would call a different
    process state.  An explanation that reorders its sensors under it is not
    reporting a property of the plant.
    """
    rng = np.random.default_rng(seed)
    e0 = np.asarray(explain_fn(Zw), dtype=np.float64)
    worst = 0.0
    for _ in range(n_probe):
        noise = rng.normal(scale=eps, size=Zw.shape).astype(np.float32)
        e1 = np.asarray(explain_fn(Zw + noise), dtype=np.float64)
        den = float(np.linalg.norm(noise))
        if den > 1e-9:
            worst = max(worst, float(np.linalg.norm(e1 - e0) / den))
    return worst


def neighbourhood_consistency(Zw_list: Sequence[np.ndarray],
                              attributions: Sequence[np.ndarray],
                              k: int = 5) -> Dict[str, float]:
    """Rank agreement between each window's attribution and its nearest neighbours'.

    Neighbours are the k closest windows by Euclidean distance in z-space, which
    is the same space the model reads, so "similar input" means similar to the
    model and not merely similar to a human eye.
    """
    X = np.stack([z.reshape(-1) for z in Zw_list])
    A = np.stack([np.asarray(a) for a in attributions])
    n = len(X)
    if n < k + 1:
        return {"neighbourhood_rho": float("nan"), "n": n}
    D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    rhos = []
    for i in range(n):
        for j in np.argsort(D[i])[:k]:
            r = spearman(A[i], A[j])
            if np.isfinite(r):
                rhos.append(r)
    return {"neighbourhood_rho": float(np.mean(rhos)) if rhos else float("nan"),
            "neighbourhood_rho_std": float(np.std(rhos)) if rhos else float("nan"),
            "n": n, "k": k}


def stability(explain_fn: Callable[[np.ndarray], np.ndarray],
              Zw_list: Sequence[np.ndarray], attributions: Sequence[np.ndarray],
              n_probe: int = 8, eps: float = 0.05, k: int = 5,
              seed: int = 0) -> Dict[str, float]:
    lip = [local_lipschitz(explain_fn, z, n_probe, eps, seed + i)
           for i, z in enumerate(Zw_list)]
    out = {"lipschitz_mean": float(np.mean(lip)), "lipschitz_max": float(np.max(lip)),
           "eps": eps, "n_probe": n_probe}
    out.update(neighbourhood_consistency(Zw_list, attributions, k))
    return out


# ──────────────────────────────────────────────────────────────────────────────
# 3. CONSISTENCY ACROSS RUNS
# ──────────────────────────────────────────────────────────────────────────────

def cross_run_consistency(attr_by_run: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Mean pairwise Spearman ρ of attributions for the SAME windows across runs.

    ``attr_by_run`` maps a run id to an (n_windows, d) attribution matrix, all
    rows describing the same windows in the same order.  Reported per window and
    averaged, so one pathological window cannot be hidden by the rest.
    """
    runs = list(attr_by_run)
    if len(runs) < 2:
        return {"consistency_rho": float("nan"), "n_runs": len(runs)}
    per_window = []
    n = min(len(attr_by_run[r]) for r in runs)
    for i in range(n):
        rs = []
        for a in range(len(runs)):
            for b in range(a + 1, len(runs)):
                r = spearman(attr_by_run[runs[a]][i], attr_by_run[runs[b]][i])
                if np.isfinite(r):
                    rs.append(r)
        if rs:
            per_window.append(float(np.mean(rs)))
    return {"consistency_rho": float(np.mean(per_window)) if per_window else float("nan"),
            "consistency_rho_std": float(np.std(per_window)) if per_window else float("nan"),
            "consistency_rho_min": float(np.min(per_window)) if per_window else float("nan"),
            "n_runs": len(runs), "n_windows": len(per_window)}


# ──────────────────────────────────────────────────────────────────────────────
# 4. BASELINE ATTRIBUTIONS (for comparison)
# ──────────────────────────────────────────────────────────────────────────────

def attribution_residual(ex) -> np.ndarray:
    """|reconstruction residual| per channel — the obvious attribution, as a control.

    Every reconstruction detector can produce this, and if the composite
    attribution does not beat it on fidelity then the extra structure in the
    explanation is decoration.
    """
    return np.abs(ex.resid).mean(0)


def attribution_random(d: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random(d)

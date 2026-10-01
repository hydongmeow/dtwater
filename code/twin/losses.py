"""
losses.py
=========
Multi-loss scoring for a RECONSTRUCTION model (§6 / §4.3).

    L_MSE   reconstruction error, weight locked at 1
    L_MAE   robustness to outliers, weight 0–1 (default 0.1)
    L_PC    physical-constraint violation, weight 0–1 (default 0.1)

Temporal and graph terms from piloss.py are dropped (prediction-based); the
physics rules are reused as-is. The Kendall-Gal uncertainty weighting is
reused too, but through ``BoundedKendallGal`` (below) rather than raw —
piloss's own version has an unbounded-divergence pathology that showed up
directly in training (see that class's docstring); ``uncertainty="kendall"``
still selects the raw piloss version, kept only to reproduce old runs.

Physics rules come from two places and are summed:
    1. ``piloss.PhysicsRuleSet``   the hand-derived range / spike rules,
                                   evaluated in MinMax space exactly as piloss
                                   expects (thresholds are in [0, 1]).
    2. ``TwinRules``               derived from the calibrated simulator spec:
                                     mass balance   |ΔL − (k_in·Q_in − k_out·Q_out)|
                                     actuator-flow  (1−s)·|Q| + s·max(0, τ − Q)
                                     level bounds   max(0, lo−L) + max(0, L−hi)
                                     rate limit     max(0, |ΔL| − r_max)
                                     flatline       max(0, α·σ_sensor − rolling |Δ|)
                                   evaluated in RAW units on a window.

The flatline rule exists because of a specific blind spot: this is a
RECONSTRUCTION model that self-attends over the whole window, so a "stuck" /
"replay" attack that freezes a sensor is nearly free to reconstruct (the
frozen value is sitting right there in the attended context) and, worse, the
controller reacting to the same frozen reading brings any paired flow to a
matching standstill — so mass-balance and rate-of-change residuals go quiet
too. Every OTHER term in this file can fall BELOW its clean baseline during a
freeze (measured on WADI custom-injection: AUROC 0.40, i.e. anti-correlated —
the composite score actively drops during the attack). Flatline is the one
signal immune to this: a live analog sensor has a calibrated noise floor
(``twin.sensor_noise``) and cannot go quieter than that floor for a sustained
window no matter what the model or the rest of the physics agree with.
Every rule residual is divided by its std on clean training windows so all
rules are in σ-units before weighting.

The model works in StandardScaler space, so both raw and MinMax views are
obtained through affine maps that keep the graph differentiable → the physics
term has a gradient with respect to the reconstruction.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from piloss import KendallGalUncertainty, PhysicsResidualCalculator, PhysicsRuleSet, RuleType


# ── affine views ──────────────────────────────────────────────────────────────

class Views:
    """z → raw, z → minmax  (all fit on train_normal)."""

    def __init__(self, std_scaler, mm_scaler):
        self.mu = torch.tensor(std_scaler.mean_, dtype=torch.float32)
        self.sd = torch.tensor(std_scaler.scale_, dtype=torch.float32)
        self.lo = torch.tensor(mm_scaler.data_min_, dtype=torch.float32)
        rng = mm_scaler.data_max_ - mm_scaler.data_min_
        self.rng = torch.tensor(np.where(rng > 0, rng, 1.0), dtype=torch.float32)

    def to(self, device):
        for k in ("mu", "sd", "lo", "rng"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    def raw(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.sd + self.mu

    def mm(self, z: torch.Tensor) -> torch.Tensor:
        return (self.raw(z) - self.lo) / self.rng


# ── rules derived from the twin ───────────────────────────────────────────────

class TwinRules:
    """Window-level physics residuals from the calibrated simulator spec."""

    # rolling window (seconds) the flatline rule averages |Δ| over, and the
    # fraction of the calibrated noise floor below which that average counts
    # as suspiciously quiet.  7 s smooths past incidental exact-repeats from
    # quantization while still reacting fast; 0.5σ leaves headroom above a
    # genuinely noisy sensor's mean step (~0.8σ for Gaussian noise) but is
    # well above what a multi-second freeze produces (→ 0).
    FLAT_WINDOW = 7
    FLAT_ALPHA = 0.5

    def __init__(self, twin, features: List[str]):
        F = {t: i for i, t in enumerate(features)}
        self.mass, self.act, self.bounds, self.rate = [], [], [], []
        for k, tk in twin.tanks.items():
            if k not in F:
                continue
            ins = [F[f] for f, _ in tk.inflows if f in F]
            outs = [F[f] for f, _ in tk.outflows if f in F]
            if ins or outs:
                self.mass.append((k, F[k], ins, outs, tk.k_in, tk.k_out))
            self.bounds.append((k, F[k], tk.lo, tk.hi))
            r_max = max(tk.k_in * sum(twin.acts[g].rated for _, g in tk.inflows if g in twin.acts),
                        tk.k_out * sum(twin.acts[g].rated for _, g in tk.outflows if g in twin.acts)) * 1.5 + 1e-3
            self.rate.append((k, F[k], r_max + 3 * twin.sensor_noise.get(k, 0.0)))
        for a, act in twin.acts.items():
            if act.flow and a in F and act.flow in F:
                self.act.append((a, F[a], F[act.flow], 0.25 * act.rated,
                                 twin.spec.off_value, twin.spec.on_value))
        # one rule per PHYSICAL mass-balance participant: tank levels, and the
        # measured flow tag actually tied to an actuator (act.flow — the same
        # set the actflow/mass rules use).  Deliberately narrower than "every
        # tag sensor_noise covers": on WADI that also includes each flow loop's
        # _CO (controller output) and _SP (setpoint) channels, which are
        # legitimately flat for long stretches in steady state by DESIGN, not
        # because anything is wrong — including them would both fire false
        # positives on normal operation and (worse) drown out the one rule
        # that actually fires during an attack in an average over many inert
        # rules (measured: 33 flat rules on WADI vs 12 on SWaT before this
        # narrowing, so the single tank that goes stuck was ~3x more diluted
        # on WADI — the reason the flatline fix helped SWaT but not WADI).
        flow_tags = {act.flow for act in twin.acts.values() if act.flow}
        level_tags = set(twin.tanks.keys())
        self.flat = [(tag, F[tag], sigma) for tag, sigma in twin.sensor_noise.items()
                     if tag in F and sigma > 1e-9 and (tag in level_tags or tag in flow_tags)]
        self.names = ([f"mass[{m[0]}]" for m in self.mass] + [f"actflow[{a[0]}]" for a in self.act]
                      + [f"bounds[{b[0]}]" for b in self.bounds] + [f"rate[{r[0]}]" for r in self.rate]
                      + [f"flat[{t[0]}]" for t in self.flat])
        # Which channels each rule reads, in the same order as `names`.  The
        # feature-level explanation needs this to route a physics violation back
        # to the sensors that caused it: a mass-balance residual is evidence
        # about the tank AND about every flow feeding or draining it, and
        # attributing it to the tank alone would point an operator at the wrong
        # instrument.
        inv = {i: t for t, i in F.items()}
        self.rule_features: List[List[str]] = (
            [[m[0]] + [inv[i] for i in m[2]] + [inv[i] for i in m[3]] for m in self.mass]
            + [[a[0], inv[a[2]]] for a in self.act]
            + [[b[0]] for b in self.bounds]
            + [[r[0]] for r in self.rate]
            + [[t[0]] for t in self.flat])
        # smallest residual worth one σ: 5 % of the fastest possible level change, 5 % of
        # rated flow, 1 % of the tank range — keeps never-violated rules from blowing up
        def _dl(k):
            tk = twin.tanks[k]
            return max(tk.k_in * sum(twin.acts[g].rated for _, g in tk.inflows if g in twin.acts),
                       tk.k_out * sum(twin.acts[g].rated for _, g in tk.outflows if g in twin.acts), 1e-3)
        self.floors = ([0.05 * _dl(m[0]) + twin.sensor_noise.get(m[0], 0.0) for m in self.mass]
                       + [0.05 * twin.acts[a[0]].rated for a in self.act]
                       + [0.01 * (b[3] - b[2]) for b in self.bounds]
                       + [0.05 * _dl(r[0]) + twin.sensor_noise.get(r[0], 0.0) for r in self.rate]
                       + [0.05 * self.FLAT_ALPHA * sigma for _, _, sigma in self.flat])

    def __len__(self):
        return len(self.names)

    def set_flat_alpha(self, beta: float) -> None:
        """Change the flatline noise-floor factor beta, for a sensitivity sweep.

        beta appears twice: in ``residuals`` and in the per-rule ``floors`` that
        were precomputed in ``__init__``.  Assigning ``FLAT_ALPHA`` alone would
        change the residual while leaving the floor at the old value, so the two
        would disagree and every flatline rule would be scaled wrongly.  The flat
        rules are the trailing ``len(self.flat)`` entries of ``floors`` (the same
        order as ``names``), so only that slice is rebuilt.
        """
        self.FLAT_ALPHA = float(beta)          # instance attr shadows the class one
        n = len(self.flat)
        if n:
            self.floors[len(self.floors) - n:] = [
                0.05 * self.FLAT_ALPHA * sigma for _, _, sigma in self.flat]

    def residuals(self, X: torch.Tensor) -> List[torch.Tensor]:
        """X raw (B, L, d) → list of (B, L) residuals in raw units."""
        B, L, _ = X.shape
        out = []
        for _, li, ins, outs, kin, kout in self.mass:
            dL = X[:, 1:, li] - X[:, :-1, li]
            q_in = sum(X[:, :-1, i] for i in ins) if ins else 0.0
            q_out = sum(X[:, :-1, i] for i in outs) if outs else 0.0
            r = (dL - (kin * q_in - kout * q_out)).abs()
            out.append(F.pad(r, (0, 1), mode="replicate") if L > 1 else r)
        for _, ai, fi, tau, off, on in self.act:
            s = ((X[:, :, ai] - off) / max(on - off, 1e-6)).clamp(0, 1)
            q = X[:, :, fi]
            out.append((1 - s) * q.abs() + s * torch.clamp(tau - q, min=0.0))
        for _, li, lo, hi in self.bounds:
            out.append(torch.clamp(lo - X[:, :, li], min=0.0) + torch.clamp(X[:, :, li] - hi, min=0.0))
        for _, li, rmax in self.rate:
            d = (X[:, 1:, li] - X[:, :-1, li]).abs()
            r = torch.clamp(d - rmax, min=0.0)
            out.append(F.pad(r, (0, 1), mode="replicate") if L > 1 else r)
        for _, li, sigma in self.flat:
            d = (X[:, 1:, li] - X[:, :-1, li]).abs()               # (B, L-1)
            k = min(self.FLAT_WINDOW, d.shape[1]) if d.shape[1] > 0 else 1
            padded = F.pad(d, (k - 1, 0), mode="replicate")        # causal: past k-1 steps only
            pooled = padded.unfold(1, k, 1).mean(-1) if d.shape[1] > 0 else d  # (B, L-1)
            r = torch.clamp(self.FLAT_ALPHA * sigma - pooled, min=0.0)
            out.append(F.pad(r, (0, 1), mode="replicate") if L > 1 else r)
        return out


# ── the physics engine ────────────────────────────────────────────────────────

class PhysicsEngine:
    """Per-point physics residual (B, L) for a batch of windows in z-space."""

    def __init__(self, plant: str, features: List[str], views: Views,
                 twin=None, use_piloss: bool = True):
        self.plant, self.features, self.views = plant, list(features), views
        self.rule_set = None
        if use_piloss:
            rs = PhysicsRuleSet(features, plant)
            if plant == "wadi":                     # piloss builds the raw-unit WADI rules by
                rs.rules = []                       # default; the scaled ones match MinMax space
                rs._build_wadi_rules_scaled()
            if len(rs.rules):
                self.rule_set = rs
                self.calc = PhysicsResidualCalculator(rs, features)
        self.twin_rules = TwinRules(twin, features) if twin is not None else None
        self.names = ([f"piloss:{r.rule_type.value}[{','.join(r.features)}]" for r in self.rule_set.rules]
                      if self.rule_set else []) + (self.twin_rules.names if self.twin_rules else [])
        # channels each rule reads, aligned with `names` — see TwinRules.rule_features
        self.rule_features: List[List[str]] = (
            ([list(r.features) for r in self.rule_set.rules] if self.rule_set else [])
            + (self.twin_rules.rule_features if self.twin_rules else []))
        self.norm = torch.ones(len(self.names))     # per-rule std on clean data
        self.floors = torch.tensor(([0.01] * len(self.rule_set.rules) if self.rule_set else [])
                                   + (self.twin_rules.floors if self.twin_rules else []), dtype=torch.float32)
        self.weights = torch.tensor(
            ([r.weight for r in self.rule_set.rules] if self.rule_set else [])
            + ([1.0] * len(self.twin_rules) if self.twin_rules else []), dtype=torch.float32)

    def __len__(self):
        return len(self.names)

    def to(self, device):
        self.views.to(device); self.norm = self.norm.to(device); self.weights = self.weights.to(device)
        self.floors = self.floors.to(device)
        return self

    def raw_residuals(self, Z: torch.Tensor) -> torch.Tensor:
        """(B, L, d) z-space → (R, B, L) un-normalised residuals."""
        B, L, d = Z.shape
        res = []
        if self.rule_set is not None:
            mm = self.views.mm(Z).reshape(B * L, d)
            rd = self.calc.compute_all_residuals(x_t=mm, x_next=mm, state=mm)
            res += [rd[f"rule_{i}"].reshape(B, L) for i in range(len(self.rule_set.rules))]
        if self.twin_rules is not None:
            res += self.twin_rules.residuals(self.views.raw(Z))
        if not res:
            return torch.zeros(0, B, L, device=Z.device)
        return torch.stack(res)

    def fit_norm(self, Z_windows: np.ndarray, batch: int = 256, device="cpu"):
        """std of every rule's residual on clean training windows (σ-normalisation)."""
        if len(self) == 0:
            return self
        acc = []
        with torch.no_grad():
            for i in range(0, len(Z_windows), batch):
                zb = torch.from_numpy(Z_windows[i:i + batch]).to(device)
                acc.append(self.raw_residuals(zb).reshape(len(self), -1).cpu())
        R = torch.cat(acc, dim=1)
        self.norm = torch.maximum(R.std(dim=1), self.floors.cpu()).to(device)
        return self

    def residual(self, Z: torch.Tensor) -> torch.Tensor:
        """weighted mean over rules of σ-normalised residuals → (B, L)."""
        if len(self) == 0:
            return torch.zeros(Z.shape[0], Z.shape[1], device=Z.device)
        R = self.raw_residuals(Z) / self.norm.view(-1, 1, 1)
        return (R * self.weights.view(-1, 1, 1)).sum(0) / self.weights.sum()

    def per_rule(self, Z: torch.Tensor) -> torch.Tensor:
        """(R, B, L) σ-normalised, for the UI's per-rule breakdown."""
        return self.raw_residuals(Z) / self.norm.view(-1, 1, 1)


# ── bounded uncertainty weighting ─────────────────────────────────────────────

class BoundedKendallGal(nn.Module):
    """Kendall & Gal (2018) homoscedastic uncertainty weighting, with the
    Liebel & Körner (2018) fix for its one well-known pathology.

    The original formula is  L_i/(2σ_i²) + log σ_i.  As an auxiliary task's
    loss L_i shrinks toward 0 (which MAE and PC are trained to do — they are
    tanh-compressed, so their ceiling is bounded, but their floor is 0), the
    optimal σ_i → 0 and log σ_i → −∞: the auxiliary REGULARISER, not the
    reconstruction, drives the composite loss to diverge without bound.
    Symptom actually observed here: ``holdout`` kept improving every single
    epoch for 60 epochs with no plateau, while mse/mae (the metrics that
    reflect genuine reconstruction quality) had already flattened out by
    ~epoch 30-40 — so `holdout` was tracking this divergence, not
    convergence, and patience-based early stopping never had a chance to
    fire. Replacing log σ_i with log(1+σ_i²) ≥ 0 makes every term, and the
    total loss, bounded below by 0: convergence of `holdout` means something
    again.

    It does NOT stop an aux task from outweighing mse.  For a task whose
    weighted value is a (≈ w·mse after anchoring), the optimal weight
    1/(2σ²) is 2/(a + sqrt(a² + 8a)) ≈ 1/sqrt(2a), against 1/(2a) for the
    original log σ: it still grows as the loss shrinks, only far more slowly.
    At the optimum the pc term's effective weight is ≈ 2.7 at mse 0.06 and
    ≈ 5.2 at mse 0.017 (vs 1 for mse; 8.3 and 29 under the original form).
    """

    def __init__(self, n_tasks: int, init_log_sigma: float = 0.0):
        super().__init__()
        self.log_sigma = nn.Parameter(torch.full((n_tasks,), init_log_sigma, dtype=torch.float32))

    def forward(self, losses: List[torch.Tensor]):
        losses = torch.stack(losses)
        if losses.dim() > 1:
            losses = losses.mean(dim=-1)
        sigma2 = torch.exp(self.log_sigma) ** 2
        weighted = losses / (2.0 * sigma2) + torch.log1p(sigma2)
        log_dict = {f"sigma_{i}": float(sigma2[i].detach().sqrt().item()) for i in range(len(losses))}
        return weighted.sum(), log_dict


# ── the composite reconstruction loss ─────────────────────────────────────────

class ReconCompositeLoss(nn.Module):
    """
    total = MSE (weight 1, locked)
          + UW( w_mae·MAE , w_pc·PC )         UW = Kendall-Gal or fixed

    MAE and PC are tanh-compressed and anchored to the MSE magnitude the same
    way piloss.CompositeLoss does, so a weight of w means "≈ w × the
    reconstruction loss".  PC is evaluated on the RECONSTRUCTION so it is
    differentiable (physics-informed, not just physics-reported).
    """

    def __init__(self, physics: Optional[PhysicsEngine], w_mae: float = 0.1, w_pc: float = 0.1,
                 uncertainty: str = "kendall_bounded", pc_scale: float = 1.0, cap: float = 10.0):
        super().__init__()
        self.physics, self.w_mae, self.w_pc = physics, w_mae, w_pc
        self.pc_scale, self.cap = pc_scale, cap
        self.use_pc = physics is not None and len(physics) > 0
        n_aux = 1 + int(self.use_pc)
        # "kendall_bounded" (default): see BoundedKendallGal.  "kendall": the
        # original unbounded formula, kept only to reproduce old runs — it
        # diverges as the aux losses shrink (see BoundedKendallGal docstring).
        # anything else: fixed unweighted sum, no learned balancing.
        if uncertainty == "kendall_bounded":
            self.uw = BoundedKendallGal(n_aux)
        elif uncertainty == "kendall":
            self.uw = KendallGalUncertainty(n_aux)
        else:
            self.uw = None

    @staticmethod
    def _anchor(x: torch.Tensor, ref: torch.Tensor, cap: float) -> torch.Tensor:
        return x * (ref / (x.detach() + 1e-8)).clamp(max=cap)

    def forward(self, x_hat: torch.Tensor, x: torch.Tensor, return_components=False):
        mse = F.mse_loss(x_hat, x)
        mae = F.l1_loss(x_hat, x)
        ref = mse.detach().clamp(min=1e-6, max=1.0)
        aux = [self.w_mae * self._anchor(torch.tanh(mae), ref, self.cap)]
        comp = {"mse": mse.item(), "mae": mae.item()}
        if self.use_pc:
            pc = self.physics.residual(x_hat).mean()
            aux.append(self.w_pc * self._anchor(torch.tanh(pc / self.pc_scale), ref, self.cap))
            comp["pc"] = pc.item()
        if self.uw is not None:
            aux_total, log = self.uw(aux)
            comp.update(log)
        else:
            aux_total = torch.stack(aux).sum()
        total = mse + aux_total
        comp["total"] = total.item()
        return (total, comp) if return_components else total


# ── per-point score terms (inference) ─────────────────────────────────────────

# How far a single channel's z-residual may push the aggregate.  ``None`` = the
# original unbounded mean-of-squares, in which one channel clipped at Z_CLIP=20
# adds 400/d to MSE — enough on its own to hold the alarm on for a whole run.
# Set e.g. RESID_CLIP = 4.0 to cap any one channel at 16/d.  ``resid`` is always
# returned unclipped so the UI still localises the true magnitude.
# Changing this changes the calibration, so recalibrate after changing it.
RESID_CLIP: Optional[float] = None


@torch.no_grad()
def score_terms(x_hat: torch.Tensor, x: torch.Tensor, physics: Optional[PhysicsEngine],
                resid_clip: Optional[float] = -1.0,
                gd: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """(B, L, d) → dict of (B, L) per-point terms + per-channel residual (B, L, d).

    ``gd`` is the graph branch's per-point neighbour deviation
    (``model.neighbour_deviation``), passed in rather than computed here because
    producing it needs the model, not just the reconstruction.  It is zero when
    no graph branch exists, which makes the no-graph arm score through exactly
    this code path with a term that contributes nothing.
    """
    err = x_hat - x
    c = RESID_CLIP if resid_clip == -1.0 else resid_clip
    e = err.clamp(-c, c) if c else err
    out = {"mse": (e ** 2).mean(-1), "mae": e.abs().mean(-1), "resid": err}
    if physics is not None and len(physics):
        out["pc"] = physics.residual(x)            # violations measured on OBSERVATIONS
        out["pc_rules"] = physics.per_rule(x)      # (R, B, L)
    else:
        out["pc"] = torch.zeros_like(out["mse"])
    out["gd"] = gd if gd is not None else torch.zeros_like(out["mse"])
    return out


TERMS = ("mse", "mae", "pc", "gd")

# Terms whose standardised contribution is clipped at zero before it enters the
# composite (see ``validation.Calibration.composite``).  The graph branch is a
# second opinion: it must be able to ADD evidence that the reconstruction and
# the physics missed, and it must never be able to SUBTRACT evidence they found.
# Without the clip a window in which the learned graph happens to look unusually
# healthy lowers the composite below what the reconstruction error alone would
# give, so a loud branch could mask an alarm it disagrees with — an unacceptable
# failure mode for a monitor, and one no amount of accuracy on average excuses.
NONNEG_TERMS = ("gd",)

# gd defaults to 0: a checkpoint trained before the graph branch existed, or an
# arm without one, scores exactly as it always did.
DEFAULT_WEIGHTS = {"mse": 1.0, "mae": 0.1, "pc": 0.1, "gd": 0.0}

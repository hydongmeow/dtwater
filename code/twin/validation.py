"""
validation.py
=============
§4 — validation on a clean, never-seen normal set.

    per channel   MAE, MSE (raw units and z-units), R²
    residuals     mean, std, skew, excess kurtosis, normality p-value,
                  drift = (mean of 2nd half − mean of 1st half) / std
    calibration   the three score terms are z-normalised by their held-out
                  mean/std; the composite threshold is a percentile or 3σ of
                  the composite ON THIS SET ONLY.

Two scoring modes are calibrated because they have different statistics:
    "all"   every position of non-overlapping windows (offline / batch)
    "last"  the last position of a sliding window (online monitoring)
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
from scipy import stats

from .data import PlantData, windows
from .losses import DEFAULT_WEIGHTS, NONNEG_TERMS, PhysicsEngine, TERMS, score_terms
from .model import neighbour_deviation_series, reconstruct


# How the per-term evidence is put on a common scale before being summed.
#
#   "rank"  each term is mapped to its empirical percentile under the HOLDOUT
#           distribution (the probability integral transform), landing in [0, 1].
#   "z"     each term is standardised by its holdout mean and std.
#
# "rank" is the default, and the reason is the drift documented in
# docs/03_detection.md §IV-2-E.  Under z-standardisation a term whose clean
# distribution is narrow reports hundreds of sigma the moment the plant's
# operating point moves, so it owns the sum and the threshold ends up in the
# wrong place: measured on SWaT, the z composite gives a 94 % alarm rate and a
# point F1 of 0.220 while its own best single term reaches 0.752.  The rank
# transform is bounded in [0, 1] per term, so a drifted term saturates and
# contributes a constant — it loses its own within-tail resolution but cannot
# swamp the terms that are still on scale.  Measured on the same checkpoint,
# rank fusion lifts SWaT from AUROC 0.814 / F1 0.220 to 0.848 / 0.622 and WADI
# from 0.629 to 0.659, with no retraining and no test label.
#
# It is inductive: the empirical CDF is fitted on the held-out normal split
# only, exactly like the mean and std it replaces.
# A third rule, "soft", sits between them: u = z / (|z| + tau).  Bounded in
# (-1, 1) like the rank but STRICTLY MONOTONE, so a drifted term is compressed
# rather than flattened and never loses its own ordering.  It is the control
# that shows which property is doing the work, and the answer is a clean one:
#
#   arm          fusion   AUROC   F1     alarm
#   A3 (no pc)   z        0.814   0.219  93.5 %
#                soft     0.822   0.229  88.1 %
#                rank     0.577   0.241  80.6 %   <- collapses
#   A4 (with pc) z        0.819   0.223  91.0 %
#                soft     0.843   0.414  35.1 %
#                rank     0.848   0.632  15.6 %   <- best
#
# Soft bounding improves the ranking everywhere and never collapses, but only
# HARD bounding repairs the operating point — and only when at least one term is
# drift-stable.  Without the physics term every remaining term saturates at 1,
# the composite becomes a constant, and the rank fusion destroys the score
# (A3, 0.577).  That is not a defect to be smoothed away: it is the measurement
# that the bounded composite is usable *because* the physics term exists.
FUSIONS = ("rank", "soft", "z")
DEFAULT_FUSION = "rank"
SOFT_TAU = 1.0


def fusion_for(scoring: Optional[Dict[str, float]]) -> str:
    """Which fusion a given scoring configuration can actually support.

    A saturating fusion needs at least one term whose clean distribution survives
    the calibration-to-deployment shift, or every term pins at 1 and the
    composite goes flat.  On these plants the physics residual is that term and
    nothing else is, so the rule is simply: **bounded fusion if the physics term
    is in the score, z otherwise.**

    This is decidable at calibration time from the weights alone — it reads no
    test data and no label — and it keeps a configuration from being reported
    under a transform it cannot support.  Without it, an original-loss arm is
    scored with the rank fusion and reports AUROC 0.577 against its own 0.814
    under z, which says something true about the transform and nothing at all
    about the arm.
    """
    w_pc = float((scoring or {}).get("w_pc", 0.0))
    return DEFAULT_FUSION if w_pc > 0 else "z"


@dataclass
class Calibration:
    plant: str
    mode: str
    mean: Dict[str, float]
    std: Dict[str, float]
    holdout_terms: Dict[str, np.ndarray]          # raw per-point terms on holdout
    n_points: int = 0
    fusion: str = DEFAULT_FUSION

    def __post_init__(self):
        self._ecdf: Dict[str, np.ndarray] = {}

    # ── per-term standardisation ────────────────────────────────────────────
    def z(self, terms: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {t: (terms[t] - self.mean[t]) / self.std[t]
                for t in TERMS if t in terms and t in self.mean}

    def rank(self, terms: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Empirical percentile of each term under its own holdout distribution."""
        if not hasattr(self, "_ecdf"):
            self._ecdf = {}
        out = {}
        for t in TERMS:
            if t not in terms or t not in self.holdout_terms:
                continue
            if t not in self._ecdf:
                self._ecdf[t] = np.sort(np.asarray(self.holdout_terms[t], dtype=np.float64))
            h = self._ecdf[t]
            out[t] = np.searchsorted(h, np.asarray(terms[t], dtype=np.float64),
                                     side="left") / max(len(h), 1)
        return out

    def soft(self, terms: Dict[str, np.ndarray], tau: float = SOFT_TAU
             ) -> Dict[str, np.ndarray]:
        """z / (|z| + tau): bounded in (-1, 1) and strictly monotone."""
        return {t: v / (np.abs(v) + tau) for t, v in self.z(terms).items()}

    def standardised(self, terms: Dict[str, np.ndarray],
                     fusion: Optional[str] = None) -> Dict[str, np.ndarray]:
        f = fusion or self.fusion
        if f == "rank":
            return self.rank(terms)
        if f == "soft":
            return self.soft(terms)
        return self.z(terms)

    # ── composite ───────────────────────────────────────────────────────────
    def composite(self, terms: Dict[str, np.ndarray], weights: Optional[Dict[str, float]] = None,
                  fusion: Optional[str] = None) -> np.ndarray:
        """Σ_t w_t · u_t, with the terms in ``NONNEG_TERMS`` floored at "normal".

        Identical to ``sum(contributions().values())`` by construction — the
        explanation's loss breakdown and the number the threshold is compared
        against are the same arithmetic, so a breakdown can never disagree with
        the decision it explains.
        """
        return sum(self.contributions(terms, weights, fusion).values())

    def contributions(self, terms, weights=None, fusion: Optional[str] = None
                      ) -> Dict[str, np.ndarray]:
        """Per-term weighted, standardised contributions; they sum to the composite.

        ``mse`` defaults to 1.0 — the composite is anchored to the reconstruction
        error — but, unlike in the pre-graph code base, it is not *locked*: an
        ablation that asks what a single term detects on its own has to be able
        to switch it off, and forcing it on would silently make every "X only"
        row an "X plus reconstruction" row.

        Terms in ``NONNEG_TERMS`` are floored at their normal level so they can
        only ever ADD evidence — under "z" that floor is 0, under "rank" it is
        the holdout median, rescaled so a term at the top of its holdout range
        still contributes its full weight.  Without the floor, a window in which
        the graph happens to look unusually healthy would pull the composite
        below what the reconstruction alone gives, and a loud branch could mask
        an alarm it disagrees with.
        """
        w = {**DEFAULT_WEIGHTS, **(weights or {})}
        f = fusion or self.fusion
        u = self.standardised(terms, f)
        out = {}
        for t, v in u.items():
            if t in NONNEG_TERMS:
                # floor at "normal": the holdout median under rank (rescaled so a
                # term at the top of its range still earns its full weight), zero
                # under the two centred transforms.
                v = (np.maximum(v - 0.5, 0.0) * 2.0) if f == "rank" else np.maximum(v, 0.0)
            out[t] = w[t] * v
        return out

    def threshold(self, weights=None, method: str = "percentile", q: float = 99.5,
                  n_sigma: float = 3.0, fusion: Optional[str] = None) -> float:
        c = self.composite(self.holdout_terms, weights, fusion)
        if method == "3sigma":
            return float(c.mean() + n_sigma * c.std())
        return float(np.percentile(c, q))

    def with_fusion(self, fusion: str) -> "Calibration":
        """A shallow view of this calibration using a different fusion rule."""
        if fusion not in FUSIONS:
            raise ValueError(f"fusion must be one of {FUSIONS}, got {fusion!r}")
        c = Calibration(self.plant, self.mode, self.mean, self.std,
                        self.holdout_terms, self.n_points, fusion)
        c._ecdf = getattr(self, "_ecdf", {})
        return c

    def to_dict(self):
        return {"plant": self.plant, "mode": self.mode, "mean": self.mean, "std": self.std,
                "holdout_terms": {k: v.astype(np.float32) for k, v in self.holdout_terms.items()},
                "n_points": self.n_points, "fusion": self.fusion}

    @classmethod
    def from_dict(cls, d):
        return cls(d["plant"], d["mode"], d["mean"], d["std"], d["holdout_terms"],
                   d.get("n_points", 0), d.get("fusion", DEFAULT_FUSION))


def _terms_np(model, Zw: np.ndarray, plant: str, physics: Optional[PhysicsEngine], device, batch=128,
              resid_clip: Optional[float] = None, with_graph: bool = True):
    """terms on every position of the given windows → dict of (n, win) arrays + resid (n, win, d).

    `resid_clip` must match the Detector's, or the calibration describes a
    different statistic from the one being thresholded."""
    xh, assdis = reconstruct(model, Zw, plant, device, batch)
    gd = (neighbour_deviation_series(model, Zw, plant, device, max(batch // 2, 8))
          if with_graph else None)
    out = {"mse": [], "mae": [], "pc": [], "gd": [], "resid": []}
    with torch.no_grad():
        for i in range(0, len(Zw), batch):
            x = torch.from_numpy(Zw[i:i + batch]).to(device)
            g = torch.from_numpy(gd[i:i + batch]).to(device) if gd is not None else None
            t = score_terms(torch.from_numpy(xh[i:i + batch]).to(device), x, physics,
                            resid_clip=resid_clip, gd=g)
            for k in out:
                out[k].append(t[k].cpu().numpy())
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["assdis"] = assdis
    return res


def validate_holdout(model, pd_: PlantData, physics: Optional[PhysicsEngine], win: int, device="cpu",
                     stride_last: int = 10, resid_clip: Optional[float] = None) -> Dict:
    """Held-out metrics + both calibrations. Returns dict(table=DataFrame, calib_all, calib_last, ...)."""
    Zho = pd_.z(pd_.holdout)
    Zw = windows(Zho, win)                                   # non-overlapping
    T = _terms_np(model, Zw, pd_.plant, physics, device, resid_clip=resid_clip)
    n_used = len(Zw) * win
    resid_z = T["resid"].reshape(-1, pd_.d)                  # x̂ − x in z-space, (n_used, d)
    x_z = Zw.reshape(-1, pd_.d)
    x_raw = pd_.holdout[:n_used]
    xhat_raw = pd_.z_inv(x_z + resid_z)
    err_raw = xhat_raw - x_raw

    rows = []
    half = n_used // 2
    for j, tag in enumerate(pd_.features):
        e, ez = err_raw[:, j], resid_z[:, j]
        ss_res = float((e ** 2).sum()); ss_tot = float(((x_raw[:, j] - x_raw[:, j].mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        sd = ez.std() + 1e-12
        try:
            p_norm = float(stats.normaltest(ez).pvalue) if len(ez) >= 20 else np.nan
        except Exception:
            p_norm = np.nan
        rows.append(dict(tag=tag, mae_raw=float(np.abs(e).mean()), mse_raw=float((e ** 2).mean()),
                         mae_z=float(np.abs(ez).mean()), mse_z=float((ez ** 2).mean()), r2=r2,
                         resid_mean=float(ez.mean()), resid_std=float(ez.std()),
                         skew=float(stats.skew(ez)), kurtosis=float(stats.kurtosis(ez)),
                         normal_p=p_norm, drift_sigma=float((ez[half:].mean() - ez[:half].mean()) / sd)))
    table = pd.DataFrame(rows)

    per_point_all = {t: T[t].reshape(-1) for t in TERMS}
    calib_all = Calibration(pd_.plant, "all",
                            {t: float(v.mean()) for t, v in per_point_all.items()},
                            {t: float(v.std() + 1e-9) for t, v in per_point_all.items()},
                            per_point_all, n_used)

    # online mode: last position of sliding windows
    Zs = windows(Zho, win, stride_last)
    Tl = _terms_np(model, Zs, pd_.plant, physics, device, resid_clip=resid_clip)
    per_point_last = {t: Tl[t][:, -1] for t in TERMS}
    calib_last = Calibration(pd_.plant, "last",
                             {t: float(v.mean()) for t, v in per_point_last.items()},
                             {t: float(v.std() + 1e-9) for t, v in per_point_last.items()},
                             per_point_last, len(Zs))

    summary = dict(
        n_points=n_used, mae_z=float(table.mae_z.mean()), mse_z=float(table.mse_z.mean()),
        r2_median=float(np.nanmedian(table.r2)), resid_std_mean=float(table.resid_std.mean()),
        max_abs_drift_sigma=float(table.drift_sigma.abs().max()),
        frac_channels_normal_p_gt_0_01=float((table.normal_p > 0.01).mean()),
    )
    return dict(table=table, calib_all=calib_all, calib_last=calib_last, summary=summary,
                resid_z=resid_z, terms_all=T, xhat_raw=xhat_raw, x_raw=x_raw)


def stability_verdict(summary: Dict) -> str:
    lines = []
    if summary["max_abs_drift_sigma"] > 0.5:
        lines.append(f"residual drift {summary['max_abs_drift_sigma']:.2f}σ on some channel — "
                     f"the held-out set is not stationary w.r.t. training; threshold may be miscalibrated")
    else:
        lines.append(f"no drift (max |Δmean| {summary['max_abs_drift_sigma']:.2f}σ)")
    if summary["r2_median"] < 0.5:
        lines.append(f"median R² {summary['r2_median']:.2f}: the model reconstructs poorly on clean data; "
                     f"train longer or check scaling")
    else:
        lines.append(f"median R² {summary['r2_median']:.2f}")
    lines.append(f"{summary['frac_channels_normal_p_gt_0_01']:.0%} of channels have ~Gaussian residuals "
                 f"(normaltest p>0.01)")
    return "; ".join(lines)


def calibrate_on_twin(model, pd_: PlantData, twin, physics: Optional[PhysicsEngine], win: int,
                      device="cpu", n: int = 20000, warmup: int = 1800, stride_last: int = 10,
                      resid_clip: Optional[float] = None, seed: Optional[int] = None) -> Dict:
    """Calibration computed on CLEAN output from the twin instead of the real holdout.

    Why this exists: the threshold is a percentile of the composite on held-out
    NORMAL data, and `run_stream.py` / the Monitoring tab score data the TWIN
    generates.  Measured on the tuned configuration, clean twin output sits at a
    median composite of +5.73 (SWaT) and +2.68 (WADI) against real-holdout
    thresholds of 65.09 and 23.78 — the threshold is 2.1x and 3.4x the twin's
    clean MAXIMUM, so no injected attack can ever reach it.  No amount of twin
    fidelity work fixes that; the reference distribution is simply the wrong one.

    The twin is deep-copied, so the caller's simulator state is untouched.

    Honesty note for the write-up: a twin-calibrated threshold measures the
    SIMULATION experiment.  Real SWaT / WADI numbers must keep using the
    real-holdout calibration, which is what `source="real"` does.
    """
    tw = copy.deepcopy(twin)
    if seed is not None:
        tw.rng = np.random.default_rng(seed)
    tw.reset()
    tw.warmup(warmup)
    X = np.asarray(tw.run(n), dtype=np.float32)
    Z = pd_.z(X)

    Zw = windows(Z, win)
    T = _terms_np(model, Zw, pd_.plant, physics, device, resid_clip=resid_clip)
    per_all = {t: T[t].reshape(-1) for t in TERMS}
    calib_all = Calibration(pd_.plant, "all",
                            {t: float(v.mean()) for t, v in per_all.items()},
                            {t: float(v.std() + 1e-9) for t, v in per_all.items()},
                            per_all, len(Zw) * win)

    Zs = windows(Z, win, stride_last)
    Tl = _terms_np(model, Zs, pd_.plant, physics, device, resid_clip=resid_clip)
    per_last = {t: Tl[t][:, -1] for t in TERMS}
    calib_last = Calibration(pd_.plant, "last",
                             {t: float(v.mean()) for t, v in per_last.items()},
                             {t: float(v.std() + 1e-9) for t, v in per_last.items()},
                             per_last, len(Zs))
    return dict(calib_all=calib_all, calib_last=calib_last, X=X,
                n_steps=int(n), warmup=int(warmup), resid_clip=resid_clip)


# ── reference graph (for the graph-level explanation) ─────────────────────────

@torch.no_grad()
def calibrate_reference_graph(model, pd_: PlantData, win: int, device="cpu",
                              n_windows: int = 512, batch: int = 32,
                              seed: int = 0) -> Optional[Dict[str, np.ndarray]]:
    """The plant's healthy dependency structure, and each edge's normal variability.

    Returns ``{"A_ref": (d, d), "mu": (d, d), "sd": (d, d)}`` computed on clean
    TRAIN windows, or None when the plant has no graph branch.

    ``A_ref`` is what "normal coupling" looks like; ``mu``/``sd`` are the mean and
    spread of the per-edge absolute deviation from it, again on clean data.  The
    graph-level explanation reports ``(|A_window − A_ref| − mu)/sd`` per edge, so
    an edge is called anomalous relative to *its own* normal variability rather
    than against a single global scale.  That distinction is what makes the
    measure usable: an in-window correlation estimated from L samples has a noise
    floor around 1/√(L−3) per edge, and a localised attack moves one edge, so an
    unstandardised average over d² edges buries the signal under that floor.
    """
    if not model.has_graph(pd_.plant):
        return None
    model.eval()
    Zw = windows(pd_.z(pd_.train), win)
    if len(Zw) == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Zw), size=min(n_windows, len(Zw)), replace=False)
    mats = []
    for i in range(0, len(idx), batch):
        xb = torch.from_numpy(Zw[idx[i:i + batch]]).to(device)
        g = model.branch[pd_.plant](xb, need_graph=True)
        A = g["A"].mean(dim=1)                                  # (B, d, d) head mean
        mats.append((0.5 * (A + A.transpose(-1, -2))).cpu().numpy())
    M = np.concatenate(mats)                                    # (N, d, d)
    A_ref = M.mean(0)
    D = np.abs(M - A_ref[None])
    return {"A_ref": A_ref.astype(np.float32),
            "mu": D.mean(0).astype(np.float32),
            "sd": np.maximum(D.std(0), 1e-6).astype(np.float32)}


# ── per-rule calibration (for the explanation) ────────────────────────────────

@torch.no_grad()
def calibrate_rules(model, pd_: PlantData, physics: Optional[PhysicsEngine], win: int,
                    device="cpu", batch: int = 64, max_windows: int = 400
                    ) -> Optional[Dict[str, np.ndarray]]:
    """Mean and spread of each physics rule's residual on clean holdout windows.

    The explanation needs this, and the detector does not.  A rule's residual is
    already in sigma-units of its own *training* variability, but several rules
    sit at a large, constant value during perfectly normal operation — SWaT's
    backwash flow FIT601 is legitimately still for most of the day, so its
    flatline residual reads ~9 sigma in every window, attack or not.  That is
    harmless for detection, because the pc term is standardised as a whole and
    the constant cancels, but it is ruinous for an explanation: the same four
    inert rules head the list for every window and the one rule that actually
    moved is buried under them.

    Reporting each rule against its OWN holdout distribution fixes that, and it
    is the quantity an operator wants anyway: not "this rule is at 9 sigma" but
    "this rule is 6 sigma above where it normally sits".
    """
    if physics is None or len(physics) == 0:
        return None
    Zw = windows(pd_.z(pd_.holdout), win)
    if len(Zw) == 0:
        return None
    Zw = Zw[:max_windows]
    acc = []
    for i in range(0, len(Zw), batch):
        x = torch.from_numpy(Zw[i:i + batch]).to(device)
        acc.append(physics.per_rule(x).reshape(len(physics), -1).cpu().numpy())
    R = np.concatenate(acc, axis=1)                                # (n_rules, N)
    # The spread floor is 1.0, NOT a numerical epsilon, and the difference
    # matters enormously.  A correct physics rule is never violated during clean
    # operation, so its residual is exactly 0 for the whole holdout — measured on
    # SWaT, 14 of 30 rules have mean 0 and std 0.  Dividing by an epsilon then
    # turns any test-time violation into ~1e7 "sigma" and the explanation becomes
    # unreadable nonsense.
    #
    # These residuals are already divided by their own training-window std
    # (PhysicsEngine.norm), so 1.0 is their natural unit and the right resolution
    # floor: for a rule that never moves on the holdout the reported value is
    # simply its violation in training sigma, which is the honest statement
    # ("this rule, which never fires when the plant is healthy, fired by X").
    # For a rule that does vary, the usual standardisation applies.  Either way
    # the constant offset is removed, which is what this calibration is for.
    return {"names": list(physics.names),
            "mean": R.mean(1).astype(np.float32),
            "std": np.maximum(R.std(1), 1.0).astype(np.float32)}

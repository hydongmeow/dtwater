"""
confidence.py
=============
Decision confidence for the composite detector (§IV-4).

An anomaly score answers "how unusual is this?".  An operator needs the next
question answered too: "how much should I trust the call you just made?"  Those
are different quantities.  A score of exactly the threshold is maximally
*uncertain* whether it is high or low; a very high score carried entirely by one
saturated channel is *loud but unsupported*; a one-second spike inside an
otherwise quiet hour is *unconfirmed*.  None of that is visible in the score.

The confidence reported here is a product of four factors in [0, 1], each
measuring a distinct way the decision could be wrong:

    C = margin · corroboration · persistence · support

``margin``          how far the score sits from the threshold, **as a fraction
                    of the room available on that side of it**: (S − τ)/(C − τ)
                    above and (τ − S)/(τ − F) below, for a composite attaining
                    [F, C].  Zero at the threshold, one at the extreme, in either
                    direction, so a confident BENIGN call and a confident alarm
                    are scored on the same footing.

                    The per-side normalisation is essential, not cosmetic.  A
                    single global spread assumes the score can move equally far
                    either way; a bounded composite cannot, because the threshold
                    is a high percentile of the holdout and therefore sits close
                    to the ceiling.  Measured on SWaT — ceiling 2.600, τ = 2.465,
                    MAD 0.635 — the symmetric form capped *every possible alarm*
                    at margin 0.175, and true positives scored 0.167: 95 % of an
                    unreachable maximum.  Where the composite is unbounded (the z
                    fusion) the spread-based form |S−τ|/(|S−τ|+s) is kept, there
                    being no range to normalise against.

``corroboration``   how much of an alarm's evidence comes from more than one
                    term.  The composite sums a reconstruction term, a
                    robustness term, a physics term and a graph term, which fail
                    for different reasons: reconstruction error rises when the
                    signal is unfamiliar, the physics residual when the
                    observations break a conservation law, the graph term when
                    a sensor stops being predictable from its neighbours.  One
                    term alone at 10σ is consistent with a broken instrument;
                    three terms at 3σ is not.  Defined as
                    (1 − max_share) · T/(T − 1) over the positive contributions,
                    so it is 0 when one term supplies everything and 1 when all
                    contribute equally.  Applied to BENIGN decisions on the same
                    footing — asking "is every channel quiet, or is one elevated
                    while the others carry the call?", a near-miss being the
                    benign decision to trust least.  An earlier version pinned it
                    to 1 for benign, which gave those cells a free pass on a
                    factor alarms were judged by and made the two incomparable.

``persistence``     the fraction of the trailing ``dwell`` points whose decision
                    agrees with this one.  A process excursion lasts; a
                    single-sample glitch does not.

``support``         1 − the fraction of input channels saturated at the scaler's
                    z-clip over this window.  A saturated channel means the
                    reading is outside anything the scalers were fitted on, so
                    the model is extrapolating and its output is an
                    extrapolation too.  This is the factor that distinguishes
                    "confidently anomalous" from "off the edge of the map", and
                    it is the only one of the four that can be low while the
                    score is extremely high.

Why a product rather than a weighted sum: these are conjunctive requirements.
A decision needs distance from the threshold AND corroboration AND persistence
AND support; being excellent on three of them does not repair a zero on the
fourth.  A sum would let one strong factor mask a disqualifying one.

Calibration uses the held-out normal split only — the same split the threshold
comes from — so no test label enters the confidence at any point.

Using it
--------
``selective_report`` turns the confidence into the decision it exists for:
abstain below a confidence quantile, route those windows to an analyst, and
measure what the retained decisions are worth.  ``risk_coverage`` sweeps that
trade-off, which is the standard way to evaluate a confidence signal and is far
more informative than a single correlation with correctness.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .losses import DEFAULT_WEIGHTS, TERMS


def _mad(x: np.ndarray) -> float:
    m = float(np.median(x))
    return max(float(np.median(np.abs(x - m))) * 1.4826, 1e-9)


def trailing_fraction(flags: np.ndarray, window: int) -> np.ndarray:
    """Fraction of the trailing ``window`` points (inclusive) that are True.

    Causal: point t sees only t−window+1 … t, so the confidence at t never
    depends on data the detector had not yet received.
    """
    flags = np.asarray(flags).astype(np.float64)
    if window <= 1:
        return flags.copy()
    c = np.concatenate([[0.0], np.cumsum(flags)])
    n = len(flags)
    idx = np.arange(n)
    lo = np.maximum(idx - window + 1, 0)
    return (c[idx + 1] - c[lo]) / (idx - lo + 1)


def composite_bounds(weights: Optional[Dict[str, float]],
                     fusion: str) -> Optional[tuple]:
    """(floor, ceiling) the composite can attain, or None when it is unbounded.

    Under the ``rank`` fusion every term is a probability-integral transform in
    [0, 1] — and the non-negative terms are floored at their holdout median and
    rescaled, so they also span [0, 1] — which puts the composite in
    [0, Σ w] exactly.  Under ``z`` / ``soft`` there is no attainable ceiling, so
    the caller falls back to a spread-based margin.

    This matters because the threshold sits at the 99.5th percentile of the
    holdout, i.e. right up against the ceiling: on SWaT, Σ w = 2.600 and
    τ = 2.465, leaving 0.135 of room above against 1.99 below.
    """
    if fusion != "rank":
        return None
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    return 0.0, float(sum(w[t] for t in TERMS))


@dataclass
class ConfidenceModel:
    """Fitted on held-out normal; applied to any scored series."""

    threshold: float
    scale: float                      # MAD of the composite on held-out normal
    holdout_composite: np.ndarray     # for the p-value / surprisal view
    dwell: int = 30
    z_clip: float = 20.0
    # Attainable range of the composite, when it has one (see composite_bounds).
    floor: Optional[float] = None
    ceiling: Optional[float] = None
    # "range"  : per-side normalisation by the room available on that side.
    #            Makes an alarm's confidence readable at face value (TP 0.738 on
    #            SWaT) and ranks TP above FN (within-attack AUC 0.954).
    # "spread" : symmetric |S-tau|/(|S-tau|+s).  Caps alarms at 0.175 on SWaT,
    #            but because false positives are then the least-confident points
    #            in the stream, abstention targets them precisely: raw precision
    #            at 91 % coverage 0.940 vs 0.680.  See docs/05 for the trade-off.
    margin_mode: str = "range"
    # "symmetric"   : corroboration applied to benign calls as well as alarms.
    # "alarm_gated" : pinned to 1.0 for benign calls (the original form).
    corrob_mode: str = "symmetric"

    @classmethod
    def fit(cls, calib, weights: Optional[Dict[str, float]] = None,
            method: str = "percentile", q: float = 99.5, dwell: int = 30,
            z_clip: float = 20.0, fusion: Optional[str] = None,
            margin_mode: str = "range",
            corrob_mode: str = "symmetric") -> "ConfidenceModel":
        c = calib.composite(calib.holdout_terms, weights)
        b = composite_bounds(weights, fusion or getattr(calib, "fusion", "z"))
        return cls(threshold=calib.threshold(weights, method, q), scale=_mad(c),
                   holdout_composite=np.asarray(c, dtype=np.float32),
                   dwell=dwell, z_clip=z_clip,
                   floor=(b[0] if b else None), ceiling=(b[1] if b else None),
                   margin_mode=margin_mode, corrob_mode=corrob_mode)

    # ── components ──────────────────────────────────────────────────────────
    def margin(self, composite: np.ndarray) -> np.ndarray:
        """How far the score sits from the threshold, as a fraction of the room
        available ON THAT SIDE of it.

        The obvious formulation, |S − τ| / (|S − τ| + s) with one global spread
        s, silently assumes the score is free to move equally far either way.  A
        bounded composite is not: the threshold is a high percentile of the
        holdout, so it sits close to the ceiling and there is far less headroom
        above it than below.  Measured on SWaT with the rank fusion — ceiling
        2.600, τ = 2.465, s = 0.635 — the *most* any alarm could score was
        0.135/(0.135+0.635) = 0.175, and true positives came in at 0.167, i.e.
        95 % of a maximum they could never exceed.  Confidence in an alarm was
        capped by the arithmetic, not by the evidence.

        Normalising each side by its own available range removes the asymmetry:
        both directions now use the full [0, 1] and "margin 0.9" means the same
        thing for an alarm as for a benign call.  Where the composite has no
        attainable ceiling (the z fusion) the spread-based form is kept, since
        there is no range to normalise against.
        """
        s = np.asarray(composite, dtype=np.float64)
        a = np.abs(s - self.threshold)
        if self.margin_mode == "spread":
            return a / (a + self.scale)
        up = ((self.ceiling - self.threshold) if self.ceiling is not None else None)
        dn = ((self.threshold - self.floor) if self.floor is not None else None)
        out = a / (a + self.scale)                       # unbounded fallback
        if up and up > 1e-12:
            hi = s > self.threshold
            out = np.where(hi, np.clip(a / up, 0.0, 1.0), out)
        if dn and dn > 1e-12:
            lo = s <= self.threshold
            out = np.where(lo, np.clip(a / dn, 0.0, 1.0), out)
        return out

    def corroboration(self, contrib: Dict[str, np.ndarray], alarm: np.ndarray
                      ) -> np.ndarray:
        """(1 − max share) · T/(T−1) over the POSITIVE contributions.

        Applied to BENIGN decisions as well as alarms.  The earlier version
        hard-coded 1.0 for benign, which made the factor incomparable between
        the two: every benign decision got a free pass on a term an alarm was
        judged by, and the cell means were not measuring the same quantity.

        The question the factor asks transfers cleanly.  For an alarm it is "is
        more than one kind of evidence implicating this window?".  For a benign
        call it is the same arithmetic on the same shares, and it answers "is
        every channel quiet, or is one of them elevated while the others carry
        the decision?" — a near-miss is exactly the benign call an operator
        should trust least.
        """
        keys = [t for t in TERMS if t in contrib]
        if len(keys) < 2:
            return np.ones(len(alarm))
        M = np.stack([np.maximum(contrib[t], 0.0) for t in keys])     # (T, n)
        tot = M.sum(0)
        share = np.divide(M, np.where(tot > 1e-12, tot, 1.0))
        T = len(keys)
        # a window with no positive contribution at all is maximally corroborated
        c = np.clip(np.where(tot > 1e-12, (1.0 - share.max(0)) * T / (T - 1), 1.0),
                    0.0, 1.0)
        if self.corrob_mode == "alarm_gated":
            c = np.where(np.asarray(alarm).astype(bool), c, 1.0)
        return c

    def persistence(self, alarm: np.ndarray) -> np.ndarray:
        a = np.asarray(alarm).astype(bool)
        frac = trailing_fraction(a, self.dwell)
        return np.where(a, frac, 1.0 - frac)

    def support(self, x_z: np.ndarray) -> np.ndarray:
        """1 − fraction of channels at the z-clip.  ``x_z`` is (n, d) z-space input."""
        if x_z is None or x_z.ndim != 2:
            return None
        sat = (np.abs(x_z) >= self.z_clip - 1e-6).mean(axis=1)
        return 1.0 - sat

    # ── the number ──────────────────────────────────────────────────────────
    def score(self, composite: np.ndarray, contrib: Optional[Dict[str, np.ndarray]] = None,
              alarm: Optional[np.ndarray] = None, x_z: Optional[np.ndarray] = None
              ) -> Dict[str, np.ndarray]:
        composite = np.asarray(composite, dtype=np.float64)
        alarm = (composite > self.threshold) if alarm is None else np.asarray(alarm).astype(bool)
        out = {"alarm": alarm, "margin": self.margin(composite),
               "persistence": self.persistence(alarm)}
        out["corroboration"] = (self.corroboration(contrib, alarm) if contrib
                                else np.ones(len(composite)))
        sup = self.support(x_z) if x_z is not None else None
        out["support"] = np.ones(len(composite)) if sup is None else sup
        out["confidence"] = (out["margin"] * out["corroboration"]
                             * out["persistence"] * out["support"])
        out["p_value"] = self.p_value(composite)
        return out

    def p_value(self, composite: np.ndarray) -> np.ndarray:
        """P(a held-out-normal window scores at least this high), with the +1 rule.

        Reported beside the confidence because it answers a different and more
        familiar question — "how often would clean operation look like this?" —
        and because its floor, 1/(n+1), makes the resolution limit of the
        calibration set explicit instead of implying a certainty the sample size
        does not support.
        """
        h = np.sort(self.holdout_composite)
        n = len(h)
        ge = n - np.searchsorted(h, np.asarray(composite), side="left")
        return (ge + 1.0) / (n + 1.0)


# ── evaluating a confidence signal ───────────────────────────────────────────

def confidence_breakdown(conf: np.ndarray, pred: np.ndarray, y: np.ndarray
                         ) -> Dict[str, Dict[str, float]]:
    """Mean confidence in each cell of the correctness × ground-truth table.

    A usable confidence signal must be higher on correct decisions than on wrong
    ones *within each ground-truth class*.  Comparing only "correct vs wrong"
    pooled across classes is confounded by prevalence: on a 12 %-attack test set
    a detector that is confidently benign everywhere scores well on that pooled
    comparison while being useless.
    """
    conf, pred, y = (np.asarray(conf, dtype=np.float64),
                     np.asarray(pred).astype(bool), np.asarray(y).astype(bool))
    correct = pred == y
    cells = {"TP": pred & y, "TN": ~pred & ~y, "FP": pred & ~y, "FN": ~pred & y}
    out = {k: {"n": int(m.sum()),
               "mean": float(conf[m].mean()) if m.any() else float("nan"),
               "median": float(np.median(conf[m])) if m.any() else float("nan"),
               "std": float(conf[m].std()) if m.any() else float("nan")}
           for k, m in cells.items()}
    for name, m in (("correct", correct), ("wrong", ~correct),
                    ("benign", ~y), ("attack", y)):
        out[name] = {"n": int(m.sum()),
                     "mean": float(conf[m].mean()) if m.any() else float("nan"),
                     "median": float(np.median(conf[m])) if m.any() else float("nan"),
                     "std": float(conf[m].std()) if m.any() else float("nan")}
    # Separation on the question that matters: does confidence rank correct
    # decisions above wrong ones?  AUROC of confidence against correctness, so a
    # value of 0.5 means the signal is worthless and below 0.5 means it is
    # actively misleading.
    out["separation"] = {"auc_correct_vs_wrong": _auc(conf, correct.astype(int)),
                         "auc_within_benign": _auc(conf[~y], correct[~y].astype(int)),
                         "auc_within_attack": _auc(conf[y], correct[y].astype(int))}
    return out


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    score, label = np.asarray(score, dtype=np.float64), np.asarray(label).astype(int)
    if label.min() == label.max() or len(label) == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    r = np.empty(len(score), dtype=np.float64)
    s = score[order]
    ranks = np.arange(1, len(score) + 1, dtype=np.float64)
    i = 0
    while i < len(s):                                  # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    r[order] = ranks
    n1 = int(label.sum())
    n0 = len(label) - n1
    return float((r[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def risk_coverage(conf: np.ndarray, pred: np.ndarray, y: np.ndarray,
                  n_points: int = 21) -> List[Dict[str, float]]:
    """Selective-prediction curve: abstain on the least confident decisions.

    At each coverage level the least-confident (1 − coverage) of the stream is
    handed to an analyst and the rest is acted on automatically.  The reported
    metrics are computed on the RETAINED subset only, which is what the
    automation is actually responsible for.

    A confidence signal is useful exactly when precision and F1 rise as coverage
    falls.  A flat curve means the signal carries no information about
    correctness, whatever its correlation with the score.
    """
    from .eval_metrics import segments

    conf, pred, y = (np.asarray(conf, dtype=np.float64),
                     np.asarray(pred).astype(bool), np.asarray(y).astype(bool))
    order = np.argsort(-conf, kind="mergesort")
    segs = segments(y)
    rows = []
    for cov in np.linspace(1.0, 0.1, n_points):
        k = max(int(round(cov * len(conf))), 1)
        idx = order[:k]
        keep = np.zeros(len(conf), dtype=bool)
        keep[idx] = True
        p, r, f = _prf(pred[idx], y[idx])
        pp, pr_, pf = _prf_retained(pred, y, keep, segs, 0.0)
        kp, kr, kf = _prf_retained(pred, y, keep, segs, 20.0)
        rows.append({"coverage": float(k / len(conf)),
                     "conf_threshold": float(conf[order[k - 1]]),
                     "precision": p, "recall": r, "f1": f,
                     "pa_precision": pp, "pa_recall": pr_, "pa_f1": pf,
                     "pak_precision": kp, "pak_recall": kr, "pak_f1": kf,
                     "accuracy": float((pred[idx] == y[idx]).mean()),
                     "attack_rate": float(y[idx].mean()),
                     "alarm_rate": float(pred[idx].mean())})
    return rows


def _prf_retained(pred, y, keep, segs, k: float = 0.0):
    """Point-adjusted P/R/F1 over the RETAINED decisions only.

    Two choices make this well defined under abstention, and both matter:

    * Segments are taken from the FULL series.  Abstaining in the middle of an
      event must not split one attack into two, which is what computing
      segments on the retained subsequence would do.
    * A segment is promoted on the strength of its retained points alone — the
      automation is credited only for evidence it actually acted on, never for a
      hit that was handed to the analyst.  Abstained points then leave the
      evaluation entirely, since the automation made no call on them.

    The alternative convention — score abstentions as benign over the full
    series — answers a different question ("what if the analyst does nothing?")
    and drives PA recall down mechanically with coverage.
    """
    pa = pred.copy()
    for s, e in segs:
        kp = keep[s:e]
        n = int(kp.sum())
        if n == 0:
            continue
        hit = float((pred[s:e] & kp).sum()) / n
        if hit > 0.0 and hit * 100.0 >= k:
            pa[s:e] = True
    return _prf(pa[keep], y[keep])


def _prf(pred: np.ndarray, y: np.ndarray):
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)


def selective_report(conf: np.ndarray, pred: np.ndarray, y: np.ndarray,
                     coverage: float = 0.9) -> str:
    rows = risk_coverage(conf, pred, y, n_points=21)
    full = rows[0]
    sel = min(rows, key=lambda r: abs(r["coverage"] - coverage))
    br = confidence_breakdown(conf, pred, y)
    lines = [
        "[confidence] decision-confidence summary",
        f"   mean confidence   TP {br['TP']['mean']:.3f} (n={br['TP']['n']:,})   "
        f"TN {br['TN']['mean']:.3f} (n={br['TN']['n']:,})",
        f"                     FP {br['FP']['mean']:.3f} (n={br['FP']['n']:,})   "
        f"FN {br['FN']['mean']:.3f} (n={br['FN']['n']:,})",
        f"   AUC(confidence ranks correct above wrong)  overall "
        f"{br['separation']['auc_correct_vs_wrong']:.3f}   "
        f"benign {br['separation']['auc_within_benign']:.3f}   "
        f"attack {br['separation']['auc_within_attack']:.3f}",
        f"   full coverage      P {full['precision']:.3f}  R {full['recall']:.3f}  "
        f"F1 {full['f1']:.3f}   |  PA  P {full['pa_precision']:.3f}  "
        f"R {full['pa_recall']:.3f}  F1 {full['pa_f1']:.3f}",
        f"   at {sel['coverage']:.0%} coverage  P {sel['precision']:.3f}  "
        f"R {sel['recall']:.3f}  F1 {sel['f1']:.3f}   |  PA  "
        f"P {sel['pa_precision']:.3f}  R {sel['pa_recall']:.3f}  "
        f"F1 {sel['pa_f1']:.3f}   "
        f"(abstain below confidence {sel['conf_threshold']:.3f})",
    ]
    return "\n".join(lines)

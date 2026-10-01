"""
eval_metrics.py
===============
The metric variants the SWaT / WADI literature reports, in one place, so our
numbers are comparable to published tables and it is always explicit which
convention a number came from.

Three conventions, most generous first
--------------------------------------
``PA``      point adjustment.  If ANY point inside a ground-truth anomaly
            segment is flagged, every point in that segment is counted as a true
            positive.  This is what AnomalyTransformer, OmniAnomaly, USAD,
            THOC and most of that line report, and it is why their F1 on SWaT /
            WADI sits around 0.9.  One correctly-flagged second inside a
            10-hour incident buys 36,000 true positives.

``PA%K``    point adjustment only if at least K % of the segment is flagged
            (Kim et al., *Towards a Rigorous Evaluation of Time-series Anomaly
            Detection*, AAAI 2022).  K=20 is the usual choice.  Sits between the
            two extremes and is much harder to game.

``point``   no adjustment.  Every second is judged on its own.  This is the
            number an operator's alarm console actually experiences, and it is
            typically 3-10x lower than PA on the same predictions.

Also provided: ``event_recall`` — the fraction of ground-truth segments that
raise at least one alarm.  For an ICS operator this is often the real objective
(catching each incident once is enough; flagging every second of it is not
required), and unlike PA it cannot be inflated by segment length.

Report all of them.  Quoting PA alone against a paper that also quotes PA is
fair; quoting PA against a point-wise number is not.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def segments(y: np.ndarray) -> List[Tuple[int, int]]:
    """Contiguous [start, end) runs of label 1."""
    y = np.asarray(y).astype(np.int8)
    d = np.diff(np.concatenate([[0], y, [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def point_adjust(pred: np.ndarray, y: np.ndarray, k: float = 0.0,
                 segs: Optional[List[Tuple[int, int]]] = None) -> np.ndarray:
    """PA (k=0) or PA%K.

    k = 0    : any hit inside a segment promotes the whole segment
    k = 20   : at least 20 % of the segment must be hit before it is promoted
    Segments that do not qualify are left exactly as predicted — they are NOT
    zeroed, which is the convention in the PA%K paper.
    """
    pred = np.asarray(pred).astype(bool).copy()
    for s, e in (segs if segs is not None else segments(y)):
        hit = pred[s:e].mean() if e > s else 0.0
        if hit > 0.0 and hit * 100.0 >= k:
            pred[s:e] = True
    return pred


def prf(pred: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """precision, recall, F1."""
    pred = np.asarray(pred).astype(bool)
    yy = np.asarray(y).astype(bool)
    tp = int((pred & yy).sum())
    fp = int((pred & ~yy).sum())
    fn = int((~pred & yy).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, (2 * p * r / (p + r) if p + r > 0 else 0.0)


def event_recall(pred: np.ndarray, y: np.ndarray,
                 segs: Optional[List[Tuple[int, int]]] = None) -> float:
    """fraction of ground-truth segments with at least one flagged point."""
    pred = np.asarray(pred).astype(bool)
    ss = segs if segs is not None else segments(y)
    return float(np.mean([pred[s:e].any() for s, e in ss])) if ss else float("nan")


def all_metrics(pred: np.ndarray, y: np.ndarray,
                segs: Optional[List[Tuple[int, int]]] = None) -> Dict[str, float]:
    """Every convention for one set of predictions."""
    segs = segs if segs is not None else segments(y)
    p, r, f = prf(pred, y)
    pa = point_adjust(pred, y, 0.0, segs)
    pp, pr_, pf = prf(pa, y)
    pk = point_adjust(pred, y, 20.0, segs)
    kp, kr, kf = prf(pk, y)
    return {"f1": f, "precision": p, "recall": r,
            "pa_f1": pf, "pa_precision": pp, "pa_recall": pr_,
            "pak_f1": kf, "pak_precision": kp, "pak_recall": kr,
            "event_recall": event_recall(pred, y, segs),
            "alarm_rate": float(np.asarray(pred).astype(bool).mean())}


def sweep_best_full(score: np.ndarray, y: np.ndarray, k: Optional[float] = 0.0,
                    n_thr: int = 300, q_lo: float = 50.0, q_hi: float = 99.995
                    ) -> Dict[str, float]:
    """Precision / recall / F1 / alarm rate at the F1-maximising threshold.

    `k=None` → no adjustment (point-wise).  This is what published tables mean by
    "best F1": the threshold is chosen ON THE TEST SET, so it is an upper bound
    rather than a deployable number.  Reported here for comparability only —
    always show the calibrated-threshold number beside it.

    Precision and recall are read off the ADJUSTED predictions, so the three are
    mutually consistent: quoting a point-wise precision next to a point-adjusted
    F1 would describe two different operating points.
    """
    score = np.asarray(score, dtype=np.float64)
    y = np.asarray(y).astype(np.int8)
    segs = segments(y)
    thrs = np.quantile(score, np.linspace(q_lo / 100.0, q_hi / 100.0, n_thr))
    thrs = np.unique(thrs)
    # A heavily tied score — which is exactly what a saturating fusion produces
    # when every term has drifted past its calibration range — collapses the
    # whole quantile grid onto one value, every candidate threshold excludes the
    # entire series, and the sweep silently reports 0.0.  That reads in a table
    # as "this configuration detects nothing", when the truth is "this score has
    # no resolution left to sweep".  Falling back to the distinct score values
    # reports whatever resolution actually remains.
    if len(thrs) < 5:
        u = np.unique(score)
        if len(u) > 1:
            lo = u[:-1]                                  # a threshold at the max flags nothing
            step = max(1, len(lo) // n_thr)
            thrs = lo[::step]
    best, best_t = -1.0, None
    for t in thrs:
        pred = score > t
        if not pred.any():
            continue
        adj = pred if k is None else point_adjust(pred, y, k, segs)
        _, _, f = prf(adj, y)
        if f > best:
            best, best_t = f, t
    if best_t is None:                       # every candidate flagged nothing
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0,
                "alarm_rate": 0.0, "threshold": float("nan")}
    pred = score > best_t
    adj = pred if k is None else point_adjust(pred, y, k, segs)
    p, r, f = prf(adj, y)
    return {"f1": f, "precision": p, "recall": r,
            "alarm_rate": float(pred.mean()), "threshold": float(best_t)}


def sweep_best(score: np.ndarray, y: np.ndarray, k: Optional[float] = 0.0,
               n_thr: int = 300, q_lo: float = 50.0, q_hi: float = 99.995
               ) -> Tuple[float, float]:
    """(best F1, alarm rate at that threshold) — see ``sweep_best_full``."""
    d = sweep_best_full(score, y, k, n_thr, q_lo, q_hi)
    return d["f1"], d["alarm_rate"]

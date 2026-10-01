"""
baseline_eval.py
================
Shared, honest evaluation for the baselines (`baseline_anomalytran.py`,
`baseline_dynamic.py`) and `diagnose_data.py`.

This is a REPORTING module, not a baseline — it is shared so that both
baselines print numbers computed exactly the same way. It imports nothing from
the project.

Why it exists
-------------
Measured on this SWaT split: a uniformly RANDOM score, flagged at 0.5 % and
point-adjusted, scores F1 = 0.9653. The Anomaly Transformer paper reports
0.9407 and DDGCT reports 0.9432. On WADI a random score at 1 % gives 0.9170
against DDGCT's 0.9014. **Every published point-adjusted number on these two
datasets is at or below the random control.** A metric a coin flip maxes out
cannot rank methods, so it cannot be the headline.

What is reported instead, in order:

  1. THRESHOLD-FREE     AUROC, PR-AUC (against the base rate), and a warning
                        when AUROC < 0.5 — an anti-correlated score is a
                        finding, not a bug (see the freeze effect).
  2. POINT-WISE F1      no adjustment, at the protocol threshold and swept.
  3. PA%K F1            Kim et al. (AAAI 2022) delay-aware adjustment: a
                        ground-truth segment is credited only when at least K %
                        of its points were actually flagged. K = 0 is ordinary
                        point adjustment, K = 100 is point-wise. K = 20 is the
                        usual compromise and is the number worth putting in a
                        paper.
  4. POINT-ADJUSTED F1  kept for table comparability with the literature, and
                        ALWAYS printed next to what a random score achieves at
                        the same flag rate.

Every F1 comes with its random-score control, so "did this detect anything"
is answerable from the block itself.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "segments", "point_adjust", "point_adjust_k", "prf_acc", "roc_auc",
    "pr_auc", "best_swept", "random_control", "report",
]

DEFAULT_QS = np.linspace(70.0, 99.95, 60)


# ── segment helpers ───────────────────────────────────────────────────────────

def segments(y):
    """[(start, end), ...] half-open ground-truth anomaly segments."""
    y = np.asarray(y).astype(np.int8)
    d = np.diff(np.concatenate([[0], y, [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(),
                    np.flatnonzero(d == -1).tolist()))


def point_adjust_k(pred, gt, segs=None, k=0.0):
    """
    PA%K (Kim et al., AAAI 2022). A ground-truth segment is filled in only if
    at least `k` percent of its points were independently flagged.

      k = 0    -> ordinary point adjustment (one hit credits the whole segment)
      k = 100  -> no adjustment at all
      k = 20   -> the usual compromise

    Predictions outside ground-truth segments are never modified, so false
    positives are counted in full either way.
    """
    pred = np.asarray(pred).astype(np.int8)
    out = pred.copy()
    if segs is None:
        segs = segments(gt)
    for a, b in segs:
        hit = pred[a:b].mean() if b > a else 0.0
        if hit * 100.0 >= k and hit > 0:
            out[a:b] = 1
    return out


def point_adjust(pred, gt, segs=None):
    """Ordinary point adjustment == PA%K with K = 0."""
    return point_adjust_k(pred, gt, segs, 0.0)


# ── scalar metrics ────────────────────────────────────────────────────────────

def prf_acc(pred, y):
    pred = np.asarray(pred).astype(np.int8)
    y = np.asarray(y).astype(np.int8)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    p = tp / (tp + fp + 1e-12)
    r = tp / (tp + fn + 1e-12)
    f1 = 2 * p * r / (p + r + 1e-12)
    return (tp + tn) / max(tp + tn + fp + fn, 1), p, r, f1


def roc_auc(s, y):
    y = np.asarray(y).astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def pr_auc(s, y):
    order = np.argsort(-np.asarray(s), kind="mergesort")
    yy = np.asarray(y)[order].astype(int)
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(int(yy.sum()), 1)
    rec = np.concatenate([[0.0], rec])
    prec = np.concatenate([[1.0], prec])
    return float(np.sum(np.diff(rec) * (prec[1:] + prec[:-1]) / 2.0))


# ── sweeps and controls ───────────────────────────────────────────────────────

def best_swept(score, y, k=None, qs=DEFAULT_QS, segs=None):
    """
    Best F1 over a quantile-threshold sweep.
      k=None -> point-wise (no adjustment)
      k=0    -> point-adjusted
      k=20   -> PA%20
    Returns (f1, precision, recall, quantile, flag_rate).
    """
    score = np.asarray(score)
    y = np.asarray(y).astype(np.int8)
    if segs is None and k is not None:
        segs = segments(y)
    best = (0.0, 0.0, 0.0, float("nan"), float("nan"))
    for q in qs:
        base = (score > np.percentile(score, q)).astype(np.int8)
        pred = base if k is None else point_adjust_k(base, y, segs, k)
        _, p, r, f = prf_acc(pred, y)
        if f > best[0]:
            best = (f, p, r, float(q), float(base.mean()))
    return best


def random_control(y, flag_rate, k=None, reps=20, seed=0, segs=None):
    """
    Mean F1 of a UNIFORMLY RANDOM score flagged at `flag_rate` (a fraction),
    under the same adjustment. This is the floor any reported F1 must clear.
    """
    y = np.asarray(y).astype(np.int8)
    if segs is None and k is not None:
        segs = segments(y)
    rng = np.random.default_rng(seed)
    fs, ps, rs = [], [], []
    for _ in range(reps):
        base = (rng.random(len(y)) < flag_rate).astype(np.int8)
        pred = base if k is None else point_adjust_k(base, y, segs, k)
        _, p, r, f = prf_acc(pred, y)
        fs.append(f); ps.append(p); rs.append(r)
    return float(np.mean(fs)), float(np.mean(ps)), float(np.mean(rs))


# ── the report ────────────────────────────────────────────────────────────────

def _verdict(auc, pw_f1, pw_rand, pa_f1, pa_rand):
    lines = []
    if not np.isfinite(auc):
        return ["  no verdict: degenerate labels"]
    if auc < 0.45:
        lines.append(
            f"  ! AUROC {auc:.4f} is BELOW chance: the score is ANTI-correlated "
            f"with attacks.")
        lines.append(
            f"    Flipping it gives {1 - auc:.4f}. On this plant that is the "
            f"freeze effect — attacks hold sensors, so an autoregressive "
            f"residual FALLS.")
    elif auc < 0.55:
        lines.append(f"  ! AUROC {auc:.4f} is at chance: the score ranks nothing.")
    if pa_f1 <= pa_rand + 0.005:
        lines.append(
            f"  ! point-adjusted F1 {pa_f1:.4f} does NOT beat the random "
            f"control {pa_rand:.4f} at the same flag rate — that column carries "
            f"no evidence of detection.")
    if pw_f1 > pw_rand + 0.02 and auc > 0.55:
        lines.append(
            f"  + point-wise F1 {pw_f1:.4f} beats random {pw_rand:.4f} and "
            f"AUROC is above chance: this score does rank.")
    if not lines:
        lines.append("  (no automatic verdict)")
    return lines


def report(title, score, y, threshold=None, k=20.0, qs=DEFAULT_QS,
           reference=None):
    """
    Print the full evaluation block for one score.

    score     : (N,) anomaly score, HIGH = anomaly
    y         : (N,) 0/1 labels
    threshold : the method's own operating threshold (POT, percentile, ...);
                None to report swept numbers only
    k         : PA%K percentage for the recommended headline row
    reference : optional string with the paper's reported numbers
    Returns a dict of everything printed.
    """
    score = np.nan_to_num(np.asarray(score, dtype=np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y).astype(np.int8)
    segs = segments(y)
    base_rate = float(y.mean())
    lens = [b - a for a, b in segs]

    auc = roc_auc(score, y)
    ap = pr_auc(score, y)

    print("\n" + "=" * 78)
    print(title)
    print("-" * 78)
    print(f"  {len(y):,} test points | {len(segs)} anomaly segment(s) | "
          f"base rate {base_rate:.2%}")
    if lens:
        big = max(lens)
        print(f"  segment length: median {int(np.median(lens))}  "
              f"max {big}  ({big / max(int(y.sum()), 1):.0%} of all "
              f"anomalous points)")

    print("\n  1. THRESHOLD-FREE  (headline — cannot be gamed by flag rate)")
    print(f"     AUROC   {auc:.4f}      chance = 0.5000")
    print(f"     PR-AUC  {ap:.4f}      chance = {base_rate:.4f}  "
          f"(lift {ap / max(base_rate, 1e-9):.2f}x)")

    out = {"auroc": auc, "pr_auc": ap, "base_rate": base_rate,
           "n_segments": len(segs)}

    rows = []
    if threshold is not None:
        base = (score > threshold).astype(np.int8)
        fr = float(base.mean())
        out["flag_rate"] = fr
        for label, kk in (("point-wise", None), (f"PA%{int(k)}", k),
                          ("point-adjusted", 0.0)):
            pred = base if kk is None else point_adjust_k(base, y, segs, kk)
            _, p, r, f = prf_acc(pred, y)
            rf, rp, rr = random_control(y, fr, kk, segs=segs)
            rows.append((label, p, r, f, rf))
        print(f"\n  2. AT THE METHOD'S OWN THRESHOLD  (flags {fr:.2%} of points)")
        print(f"     {'metric':<16}{'P':>9}{'R':>9}{'F1':>9}"
              f"{'random F1':>12}{'lift':>9}")
        for label, p, r, f, rf in rows:
            print(f"     {label:<16}{p:>9.4f}{r:>9.4f}{f:>9.4f}"
                  f"{rf:>12.4f}{f - rf:>+9.4f}")
        out["at_threshold"] = {lab: dict(precision=p, recall=r, f1=f,
                                         random_f1=rf)
                              for lab, p, r, f, rf in rows}

    print(f"\n  3. BEST OVER A THRESHOLD SWEEP  (upper bound on any thresholder)")
    print(f"     {'metric':<16}{'P':>9}{'R':>9}{'F1':>9}"
          f"{'random F1':>12}{'lift':>9}{'flags':>9}")
    swept = {}
    for label, kk in (("point-wise", None), (f"PA%{int(k)}", k),
                      ("point-adjusted", 0.0)):
        f, p, r, q, fr = best_swept(score, y, kk, qs, segs)
        rf, _, _ = random_control(y, fr, kk, segs=segs)
        print(f"     {label:<16}{p:>9.4f}{r:>9.4f}{f:>9.4f}"
              f"{rf:>12.4f}{f - rf:>+9.4f}{fr:>9.2%}")
        swept[label] = dict(precision=p, recall=r, f1=f, quantile=q,
                            flag_rate=fr, random_f1=rf)
    out["swept"] = swept

    print("\n  4. VERDICT")
    pw = swept["point-wise"]
    pa = swept["point-adjusted"]
    for line in _verdict(auc, pw["f1"], pw["random_f1"],
                         pa["f1"], pa["random_f1"]):
        print(line)
    if reference:
        print(f"\n  paper reports: {reference}")
    print("=" * 78)
    return out

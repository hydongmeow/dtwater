"""
scripts/mitre_table.py
======================
Detection on SIMULATED MITRE ATT&CK for ICS campaigns, every arm x every seed,
in the same table shape as the public-data results (§IV-3 / §V).

    python scripts/mitre_table.py --plant swat --trials 8 --steps 9000 \
        --out reports/paper/mitre_swat.csv

Why this exists next to evaluate_mitre_compare.py
-------------------------------------------------
``evaluate_mitre_compare.py`` answers "does model A beat model B on the same
injected attacks?" — paired, two models, sign test.  It reports the MEDIAN over
techniques of a metric computed inside a window around each attack.  When fewer
than half the techniques are detected at the deployed threshold that median is
exactly 0, which is correct for what it measures and useless as a table cell.

This script answers the other question: "what does each arm score on simulated
attack data, as a detector?"  Metrics are computed over the WHOLE simulated
series per trial — every technique and all the clean run between them — which is
the same quantity the public-data table reports, just on twin data.  That makes
the two tables directly comparable, which the windowed per-technique medians
never were.

Pairing is preserved: the campaigns are generated ONCE from a reference twin and
every model scores the identical arrays.  Models are loaded one at a time
because a checkpoint carries its plant bundles (~300 MB each) and 25 of them do
not fit in memory at once.

Thresholds come from each checkpoint's TWIN calibration, so run

    python scripts/calibrate_twin.py --run <ckpt> --plant <plant> --write

for every checkpoint first.  A checkpoint without it is skipped and named in the
summary rather than silently scored at a threshold that can never fire.
"""
from __future__ import annotations

import argparse
import copy
import gc
import os
import sys
from collections import defaultdict
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np                                                        # noqa: E402
import torch                                                              # noqa: E402

from baseline_eval import pr_auc, roc_auc                                 # noqa: E402
from evaluate_mitre_compare import load_detector                          # noqa: E402
from twin.eval_metrics import all_metrics                                 # noqa: E402
from twin.mitreattacks import random_mitre_campaign                       # noqa: E402
from twin.pipeline import ARMS, load_run                                  # noqa: E402

COLUMNS = ["AUROC", "PA-P", "PA-R", "PA-F1", "PAK-F1"]
KEYS = ["auroc", "pa_precision", "pa_recall", "pa_f1", "pak_f1"]


def series_metrics(r: Dict, y: np.ndarray, win: int) -> Dict[str, float]:
    """Pooled metrics over one whole simulated run.

    ``score_series(..., mode='last')`` emits one score per window, and window i
    ends at sample i + win - 1, so the label for score i is ``y[i + win - 1]``.
    Getting this offset wrong shifts every label by the window length and is
    invisible in the output, so the lengths are clipped explicitly.
    """
    yy = np.asarray(y)[win - 1:].astype(bool)
    s = np.asarray(r["composite"], dtype=np.float64)
    p = np.asarray(r["alarm"]).astype(bool)
    k = min(len(yy), len(s), len(p))
    yy, s, p = yy[:k], s[:k], p[:k]
    if k == 0 or yy.all() or not yy.any():
        return {}                                   # no usable contrast this trial
    m = all_metrics(p, yy)
    return {"auroc": roc_auc(s, yy), "pr_auc": pr_auc(s, yy),
            "pa_precision": m["pa_precision"], "pa_recall": m["pa_recall"],
            "pa_f1": m["pa_f1"], "pak_f1": m["pak_f1"],
            "f1": m["f1"], "precision": m["precision"], "recall": m["recall"],
            "event_recall": m["event_recall"], "alarm_rate": m["alarm_rate"],
            "attack_rate": float(yy.mean())}


def generate_trials(ref_twin, trials: int, steps: int, warmup: int, seed: int,
                    n_attacks: int) -> List[tuple]:
    """(X, y) per trial, generated once so every model scores identical data."""
    out = []
    for t in range(trials):
        s = seed + t
        tw = copy.deepcopy(ref_twin)
        tw.rng = np.random.default_rng(s)
        tw.reset()
        tw.warmup(warmup)
        try:
            camp = random_mitre_campaign(tw, steps, n_attacks=n_attacks, seed=s)
            X, y = tw.run(steps, attacks=camp, return_labels=True)
        except Exception as e:
            print(f"  [trial {t}] skipped ({type(e).__name__}: {e})")
            continue
        out.append((X, np.asarray(y)))
        print(f"  [trial {t}] {len(camp)} techniques, {len(y):,} steps, "
              f"attack rate {np.mean(y):.2%}")
    return out


def checkpoints_for(arm: str, ckpt_dir: str, seeds: List[int]) -> List[str]:
    out = []
    for s in seeds:
        p = os.path.join(ckpt_dir, f"{arm}_s{s}")
        if os.path.exists(os.path.join(p, "model.pt")):
            out.append(p)
    return out


def cell(v: List[float]) -> str:
    v = [float(x) for x in v if x is not None and np.isfinite(float(x))]
    if not v:
        return "--"
    if len(v) == 1:
        return f"{v[0]:.4f}"
    return f"{np.mean(v):.4f}±{np.std(v, ddof=1):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="swat")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--warmup", type=int, default=1800)
    ap.add_argument("--n-attacks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--common-scoring", action="store_true",
                    help="force identical weights+fusion on every arm, isolating the model")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    out = a.out or os.path.join("reports/paper", f"mitre_{a.plant}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)

    jobs = [(arm, c) for arm in a.arms
            for c in checkpoints_for(arm, a.ckpt_dir, a.seeds)]
    if not jobs:
        raise SystemExit(f"no checkpoints under {a.ckpt_dir} for arms {a.arms}")
    print(f"[mitre] {len(jobs)} checkpoint(s) over {len(a.arms)} arm(s), "
          f"{a.trials} trial(s) x {a.steps} steps, plant={a.plant}, "
          f"scoring={'common' if a.common_scoring else 'arm-matched'}")

    # ── campaigns: generated once, from the first checkpoint's twin ──────────
    print(f"\n[mitre] generating campaigns from {jobs[0][1]}")
    ref_run = load_run(jobs[0][1], a.device)
    ref_twin = copy.deepcopy(ref_run["bundles"][a.plant].twin)
    del ref_run
    gc.collect()
    trials = generate_trials(ref_twin, a.trials, a.steps, a.warmup,
                             a.seed, a.n_attacks)
    if not trials:
        raise SystemExit("every trial failed to generate")

    # ── score every model on those same arrays ──────────────────────────────
    per_arm = defaultdict(lambda: defaultdict(list))
    skipped = []
    for arm, ck in jobs:
        try:
            run, b, det = load_detector(ck, a.plant, a.device, "twin",
                                        common=a.common_scoring)
        except SystemExit as e:
            print(f"  {os.path.basename(ck)}: SKIPPED — {e}")
            skipped.append(ck)
            continue
        vals = defaultdict(list)
        for X, y in trials:
            m = series_metrics(det.score_series(X, mode="last"), y, det.win)
            for k, v in m.items():
                vals[k].append(v)
        # one number per checkpoint = mean over its trials; seeds give the spread
        for k, v in vals.items():
            per_arm[arm][k].append(float(np.mean(v)))
        print(f"  {os.path.basename(ck):<22} "
              + "  ".join(f"{c} {np.mean(vals[k]):.4f}"
                          for c, k in zip(COLUMNS, KEYS) if vals.get(k)))
        del run, b, det
        gc.collect()
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()

    # ── table ───────────────────────────────────────────────────────────────
    order = [x for x in a.arms if x in per_arm]
    n = max((len(per_arm[x]["auroc"]) for x in order), default=0)
    # The attack rate belongs in the header: on twin data it is far higher than
    # on the real test set, and precision cannot be read without it.
    rate = np.mean([np.mean(per_arm[x]["attack_rate"]) for x in order
                    if per_arm[x].get("attack_rate")]) if order else float("nan")
    scoring = "common" if a.common_scoring else "arm-matched"
    header = [f"{a.plant.upper()} simulated, {scoring} ({n} seeds, "
              f"attack rate {rate:.1%})"] + COLUMNS
    rows = [[arm] + [cell(per_arm[arm][k]) for k in KEYS] for arm in order]

    with open(out, "w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(r) + "\n")

    detail = out.replace(".csv", "_detail.csv")
    extra = ["precision", "recall", "f1", "pr_auc", "event_recall",
             "alarm_rate", "attack_rate"]
    with open(detail, "w", encoding="utf-8") as f:
        f.write("arm," + ",".join(extra) + "\n")
        for arm in order:
            f.write(arm + "," + ",".join(cell(per_arm[arm][k]) for k in extra) + "\n")

    w = [max(len(header[i]), *(len(r[i]) for r in rows)) for i in range(len(header))]
    print("\n" + " | ".join(h.ljust(w[i]) for i, h in enumerate(header)))
    for r in rows:
        print(" | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))
    if skipped:
        print(f"\n[mitre] {len(skipped)} checkpoint(s) skipped for missing twin "
              f"calibration:\n  " + "\n  ".join(skipped))
        print("  fix: python scripts/calibrate_twin.py --run <ckpt> "
              f"--plant {a.plant} --write")
    print(f"\n[mitre] wrote {out} and {detail}")


if __name__ == "__main__":
    main()

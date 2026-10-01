"""
scripts/xai_consistency.py
==========================
Cross-seed consistency of the explanations (§IV-4-G).

    python scripts/xai_consistency.py --plant swat \
        --runs checkpoints/A5_full_s0 checkpoints/A5_full_s1 checkpoints/A5_full_s2 \
        --out reports/xai_swat/consistency.json

Independently seeded models are asked to explain the **same** windows, and the
mean pairwise Spearman correlation of their sensor attributions is reported per
window and averaged.

Low consistency does not by itself mean the explanations are wrong — several
channels may carry genuinely redundant evidence, and two models can split that
evidence differently while both being right. What it does is bound how much
weight a single run's explanation can carry in an incident report, which is a
number a reviewer will ask for and which is not measurable without the multi-seed
protocol the ablation already requires.

Two controls are reported alongside:

* the same statistic for a plain ``|residual|`` attribution, which every
  reconstruction detector can produce — if the composite attribution is not more
  consistent than that, its extra structure is not buying stability;
* the consistency of a *random* attribution, which is the floor.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                        # noqa: E402
import torch                                                              # noqa: E402

from twin.data import windows                                             # noqa: E402
from twin.pipeline import load_run                                        # noqa: E402
from twin.validation import calibrate_rules                               # noqa: E402
from twin.xai import explain_window                                       # noqa: E402
from twin.xai_metrics import (attribution_residual, cross_run_consistency,  # noqa: E402
                              spearman)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--plant", default="swat")
    ap.add_argument("--n-windows", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    if len(a.runs) < 2:
        raise SystemExit("cross-run consistency needs at least two runs")

    # The window INDICES must be identical across runs.  They are chosen once,
    # from the first run's data, and every run explains exactly those.
    first = load_run(a.runs[0], a.device)
    b0 = first["bundles"][a.plant]
    win = first["model"].win
    Z = b0.pd.z(b0.pd.test)
    Zw = windows(Z, win)
    y = np.asarray(b0.pd.y_test)
    y_win = np.array([y[i * win:(i + 1) * win].mean() > 0.5 for i in range(len(Zw))])
    rng = np.random.default_rng(a.seed)
    atk, ben = np.flatnonzero(y_win), np.flatnonzero(~y_win)
    k = min(a.n_windows // 2, len(atk), len(ben))
    sel = (np.concatenate([rng.choice(atk, k, replace=False),
                           rng.choice(ben, k, replace=False)])
           if k else rng.choice(len(Zw), min(a.n_windows, len(Zw)), replace=False))
    print(f"[consistency] {len(a.runs)} runs x {len(sel)} shared windows "
          f"({int(y_win[sel].sum())} attack, {int((~y_win[sel]).sum())} benign)")

    attr_by_run, resid_by_run = {}, {}
    for path in a.runs:
        run = first if path == a.runs[0] else load_run(path, a.device)
        model, bundle = run["model"], run["bundles"][a.plant]
        # Building the detector is what puts each calibration on the fusion its
        # configuration supports (validation.fusion_for); the attributions are a
        # re-partition of the composite, so they depend on it.
        bundle.detector(model, a.device)
        sc = bundle.scoring or {}
        wts = {"mae": sc.get("w_mae", 0.0), "pc": sc.get("w_pc", 0.0),
               "gd": sc.get("w_gd", 0.0)}
        rs = calibrate_rules(model, bundle.pd, bundle.physics, win, a.device)
        A, R = [], []
        for i in sel:
            ex = explain_window(model, bundle, Zw[i][None], index=int(i) * win,
                                label=int(y_win[i]), mode="all", weights=wts,
                                rule_stats=rs, device=a.device)
            A.append(np.abs(ex.feature_attr))
            R.append(attribution_residual(ex))
        tag = os.path.basename(path.rstrip("/\\"))
        attr_by_run[tag] = np.stack(A)
        resid_by_run[tag] = np.stack(R)
        print(f"  {tag}: explained {len(A)} windows")

    d = attr_by_run[list(attr_by_run)[0]].shape[1]
    rand_by_run = {t: rng.random((len(sel), d)) for t in attr_by_run}

    out = {
        "plant": a.plant, "runs": list(attr_by_run), "n_windows": int(len(sel)),
        "composite": cross_run_consistency(attr_by_run),
        "residual_baseline": cross_run_consistency(resid_by_run),
        "random_floor": cross_run_consistency(rand_by_run),
    }
    # how far each run's composite attribution sits from its own residual one —
    # context for reading the two consistency numbers against each other
    rho = [float(np.nanmean([spearman(attr_by_run[t][i], resid_by_run[t][i])
                             for t in attr_by_run]))
           for i in range(len(sel))]
    out["composite_vs_residual_rho"] = float(np.nanmean(rho))

    print(f"\n  composite attribution  rho = {out['composite']['consistency_rho']:.3f} "
          f"+- {out['composite']['consistency_rho_std']:.3f} "
          f"(worst window {out['composite']['consistency_rho_min']:.3f})")
    print(f"  |residual| baseline    rho = {out['residual_baseline']['consistency_rho']:.3f}")
    print(f"  random floor           rho = {out['random_floor']['consistency_rho']:.3f}")
    print(f"  composite vs residual  rho = {out['composite_vs_residual_rho']:.3f}")

    path = a.out or os.path.join("reports", f"xai_{a.plant}", "consistency.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"\n[saved] {path}")


if __name__ == "__main__":
    main()

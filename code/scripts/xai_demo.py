"""
scripts/xai_demo.py
===================
The explainability demonstration (§IV-4), on SWaT by default.

    python scripts/xai_demo.py --run checkpoints/A5_full_s0 --plant swat \
        --out-dir reports/xai_swat

Produces, in order:

1. **Case figures.**  Four representative windows — a detected attack, a missed
   attack, a false alarm and a confidently benign window — each explained at all
   four levels plus the loss breakdown.  The cases are chosen by the detector's
   own outcome, not hand-picked, and the selection rule is printed.

2. **Fidelity.**  Comprehensiveness / sufficiency of the feature attribution
   against a random-ranking control, plus the deletion curve.  Also evaluated for
   a plain |residual| attribution, so the composite attribution has to earn the
   extra structure.

3. **Stability.**  Local Lipschitz constant under small input perturbations and
   rank agreement between an anchor window and its nearest neighbours.

4. **Confidence.**  Mean confidence in every correctness cell, the AUC of
   confidence against correctness within each ground-truth class, and the
   selective-prediction (risk–coverage) curve that says what the confidence is
   *for*.

Everything is written to ``--out-dir``: PNGs for the figures and a single
``xai_metrics.json`` with every number, so the paper's text can quote them
without re-running.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                        # noqa: E402
import torch                                                              # noqa: E402

from twin.confidence import (ConfidenceModel, confidence_breakdown,       # noqa: E402
                             risk_coverage, selective_report)
from twin.data import windows                                             # noqa: E402
from twin.pipeline import load_run                                        # noqa: E402
from twin.validation import calibrate_rules                                # noqa: E402
from twin.xai import (PALETTE, Explanation, explain_and_plot,             # noqa: E402
                      explain_window, _mpl, _save, _style)
from twin.xai_metrics import (attribution_residual, clean_reference_windows,  # noqa: E402
                              fidelity, spearman, stability)


# ──────────────────────────────────────────────────────────────────────────────
# case selection
# ──────────────────────────────────────────────────────────────────────────────

def pick_cases(r, y, win: int, n_each: int = 1, seed: int = 0):
    """One window index per outcome class, chosen by rank rather than by hand.

    For each of TP / FN / FP / TN the *median* case by composite score within
    that class is taken, so the figure shows a typical member of the class and
    not the most flattering one.  Window w covers points [w·win, (w+1)·win) in
    "all" mode, and a window is labelled by the majority label inside it.
    """
    comp = r["composite"]
    n_win = len(comp) // win
    out = {}
    lab = np.array([y[i * win:(i + 1) * win].mean() > 0.5 for i in range(n_win)])
    alarm = np.array([np.asarray(r["alarm"])[i * win:(i + 1) * win].mean() > 0.5
                      for i in range(n_win)])
    score = np.array([comp[i * win:(i + 1) * win].mean() for i in range(n_win)])
    for name, m in (("TP", alarm & lab), ("FN", ~alarm & lab),
                    ("FP", alarm & ~lab), ("TN", ~alarm & ~lab)):
        idx = np.flatnonzero(m)
        if len(idx) == 0:
            continue
        med = idx[np.argsort(score[idx])[len(idx) // 2]]
        out[name] = {"window": int(med), "start": int(med * win),
                     "label": int(lab[med]), "alarm": bool(alarm[med]),
                     "score": float(score[med]), "n_in_class": int(len(idx))}
    return out


def sample_windows(Zw: np.ndarray, y_win: np.ndarray, n: int, seed: int = 0):
    """A balanced sample of window indices for the metric passes."""
    rng = np.random.default_rng(seed)
    atk = np.flatnonzero(y_win)
    ben = np.flatnonzero(~y_win)
    k = min(n // 2, len(atk), len(ben))
    if k == 0:
        return rng.choice(len(Zw), size=min(n, len(Zw)), replace=False)
    return np.concatenate([rng.choice(atk, k, replace=False),
                           rng.choice(ben, k, replace=False)])


# ──────────────────────────────────────────────────────────────────────────────
# figures that are about the metrics rather than one window
# ──────────────────────────────────────────────────────────────────────────────

def plot_fidelity(fid: dict, fid_res: dict, path: str):
    plt = _mpl()
    fig, (a0, ai, a1) = plt.subplots(1, 3, figsize=(18, 4.8))
    ks = fid["ks"]
    a0.plot(ks, fid["deletion_curve"], "o-", color=PALETTE["hot"], lw=1.8,
            label="composite attribution")
    a0.plot(ks, fid_res["deletion_curve"], "s--", color=PALETTE["mse"], lw=1.4,
            label="|residual| attribution")
    a0.plot(ks, fid["deletion_curve_random"], "^:", color=PALETTE["sub"], lw=1.4,
            label="random ranking (control)")
    a0.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
    _style(a0, "Fidelity — deletion\n(top-k sensors replaced by a clean window;\n"
               "a faithful ranking drops fastest)",
           xlabel="k sensors replaced", ylabel="fraction of the score removed")

    ai.plot(ks, fid["insertion_curve"], "o-", color=PALETTE["hot"], lw=1.8,
            label="composite attribution")
    ai.plot(ks, fid_res["insertion_curve"], "s--", color=PALETTE["mse"], lw=1.4,
            label="|residual| attribution")
    ai.plot(ks, fid["insertion_curve_random"], "^:", color=PALETTE["sub"], lw=1.4,
            label="random ranking (control)")
    ai.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
    _style(ai, "Fidelity — insertion\n(only the top-k kept, rest from a clean window;\n"
               "a faithful ranking rises fastest)",
           xlabel="k sensors kept", ylabel="fraction of the score recovered")

    names = ["comprehensiveness", "comprehensiveness_gain", "sufficiency",
             "sufficiency_gain"]
    x = np.arange(len(names))
    a1.bar(x - 0.18, [fid[n.replace("comprehensiveness", "comp").replace("sufficiency", "suff")]
                      if n in ("comprehensiveness", "sufficiency") else fid[n]
                      for n in names], width=0.34, color=PALETTE["hot"],
           label="composite")
    a1.bar(x + 0.18, [fid_res[n.replace("comprehensiveness", "comp").replace("sufficiency", "suff")]
                      if n in ("comprehensiveness", "sufficiency") else fid_res[n]
                      for n in names], width=0.34, color=PALETTE["mse"],
           label="|residual|")
    a1.set_xticks(x)
    a1.set_xticklabels(["compr.", "compr. gain", "suff.", "suff. gain"], fontsize=8)
    a1.axhline(0, color=PALETTE["sub"], lw=0.8)
    a1.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
    _style(a1, "Fidelity summary\n(gain = over a random ranking; higher is better)")
    return _save(fig, path)


def plot_confidence(conf: np.ndarray, pred: np.ndarray, y: np.ndarray,
                    comps: dict, rc: list, path: str):
    plt = _mpl()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    (a0, a1), (a2, a3) = axes

    all_cells = {"TP": pred & y, "TN": ~pred & ~y, "FP": pred & ~y, "FN": ~pred & y}
    cols = {"TP": PALETTE["gd"], "TN": PALETTE["cool"],
            "FP": PALETTE["pc"], "FN": PALETTE["hot"]}
    # An operating point can leave a cell empty (no alarms at all ⇒ no TP, no FP).
    # Every panel then has to agree on which cells exist, or the component bars
    # are built over four groups while the axis has two.
    cells = {k: m for k, m in all_cells.items() if m.any()}
    data = [conf[m] for m in cells.values()]
    labs = list(cells)
    # Set the tick labels separately rather than via a boxplot kwarg: the kwarg
    # was `labels` up to matplotlib 3.8, renamed `tick_labels` in 3.9 and the old
    # name removed in 3.10, so either spelling breaks on some version the cluster
    # might have.  Ticks are 1..n for a vertical boxplot.
    bp = a0.boxplot(data, patch_artist=True, showfliers=False)
    a0.set_xticks(range(1, len(labs) + 1))
    a0.set_xticklabels(labs)
    for patch, k in zip(bp["boxes"], labs):
        patch.set_facecolor(cols[k])
        patch.set_alpha(0.75)
    _style(a0, "Decision confidence by outcome\n(a usable signal is high on TP/TN, low on FP/FN)",
           ylabel="confidence")

    for k, m in cells.items():
        if m.any():
            a1.hist(conf[m], bins=40, range=(0, 1), histtype="step", lw=1.6,
                    color=cols[k], label=f"{k} (n={int(m.sum()):,})", density=True)
    a1.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
    _style(a1, "confidence distribution per outcome", xlabel="confidence",
           ylabel="density")

    keys = ["margin", "corroboration", "persistence", "support"]
    width = 0.2
    for i, k in enumerate(keys):
        v = [float(np.mean(comps[k][m])) if m.any() else np.nan for m in cells.values()]
        a2.bar(np.arange(len(labs)) + (i - 1.5) * width, v, width=width, label=k)
    a2.set_xticks(np.arange(len(labs)))
    a2.set_xticklabels(labs, fontsize=9)
    a2.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
    _style(a2, "which factor separates the outcomes", ylabel="mean component value")

    cov = [r["coverage"] for r in rc]
    a3.plot(cov, [r["f1"] for r in rc], "o-", color=PALETTE["hot"], label="F1")
    a3.plot(cov, [r["precision"] for r in rc], "s--", color=PALETTE["mse"],
            label="precision")
    a3.plot(cov, [r["recall"] for r in rc], "^:", color=PALETTE["gd"], label="recall")
    a3.invert_xaxis()
    a3.legend(fontsize=8, facecolor=PALETTE["panel"], labelcolor=PALETTE["sub"])
    _style(a3, "Selective prediction — abstain on the least confident\n"
               "(rising curves mean the confidence is informative)",
           xlabel="coverage (fraction acted on automatically)", ylabel="metric on retained")
    return _save(fig, path)


# ──────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--plant", default="swat")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--n-metric-windows", type=int, default=40,
                    help="windows used for the fidelity / stability passes")
    ap.add_argument("--n-stability", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--margin-mode", default="range", choices=("range", "spread"),
                    help="confidence margin: per-side range, or symmetric spread")
    ap.add_argument("--corrob-mode", default="symmetric",
                    choices=("symmetric", "alarm_gated"),
                    help="apply corroboration to benign calls, or pin it to 1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    out_dir = a.out_dir or os.path.join("reports", f"xai_{a.plant}")
    os.makedirs(out_dir, exist_ok=True)
    run = load_run(a.run, a.device)
    model, bundle = run["model"], run["bundles"][a.plant]
    win = model.win
    det = bundle.detector(model, a.device)
    sc = bundle.scoring or {}
    wts = {"mae": sc.get("w_mae", 0.0), "pc": sc.get("w_pc", 0.0), "gd": sc.get("w_gd", 0.0)}
    results = {"run": a.run, "plant": a.plant, "weights": wts,
               "margin_mode": a.margin_mode, "corrob_mode": a.corrob_mode,
               "has_graph": bool(model.has_graph(a.plant))}

    print(f"=== scoring {a.plant} test set ===")
    t0 = time.time()
    r = det.score_series(bundle.pd.test, mode="all")
    y = np.asarray(bundle.pd.y_test)[r["index"]].astype(int)
    pred = np.asarray(r["alarm"]).astype(bool)
    print(f"  {len(y):,} points in {time.time() - t0:.0f}s   "
          f"alarm {pred.mean():.2%}  attack {y.mean():.2%}")

    # ── 1. case figures ─────────────────────────────────────────────────────
    cases = pick_cases(r, y, win)
    print("\n=== case windows (median of each outcome class) ===")
    cm = ConfidenceModel.fit(bundle.calib_all, wts, q=sc.get("q", 99.5), dwell=30,
                             z_clip=bundle.pd.Z_CLIP,
                             fusion=bundle.calib_all.fusion,
                             margin_mode=a.margin_mode, corrob_mode=a.corrob_mode)
    rule_stats = calibrate_rules(model, bundle.pd, bundle.physics, win, a.device)
    if rule_stats:
        print(f"  per-rule holdout calibration: {len(rule_stats['names'])} rule(s)")
    Ztest = bundle.pd.z(bundle.pd.test)
    results["cases"] = {}
    for name, info in cases.items():
        Zw = Ztest[info["start"]:info["start"] + win][None].astype(np.float32)
        if Zw.shape[1] != win:
            continue
        ex = explain_window(model, bundle, Zw, index=info["start"], label=info["label"],
                            mode="all", weights=wts, conf_model=cm, rule_stats=rule_stats, device=a.device)
        print(f"\n--- {name} (n in class {info['n_in_class']:,}) ---")
        print(ex.summary())
        paths = explain_and_plot(ex, out_dir, f"{name.lower()}")
        results["cases"][name] = {
            **info, "composite": ex.composite, "threshold": ex.threshold,
            "alarm": ex.alarm, "additivity": ex.check(),
            "term_contrib": ex.term_contrib, "confidence": ex.confidence,
            "top_features": ex.top_features(8), "top_rules": ex.top_rules(5),
            "top_edges": ex.top_edges(5),
            "graph_share_mean": (float(ex.graph_share_t.mean())
                                 if ex.graph_share_t is not None else None),
            "figures": paths}

    # ── 2 & 3. fidelity and stability ───────────────────────────────────────
    Zw_all = windows(Ztest, win)
    y_win = np.array([y[i * win:(i + 1) * win].mean() > 0.5 for i in range(len(Zw_all))])
    sel = sample_windows(Zw_all, y_win, a.n_metric_windows, a.seed)
    print(f"\n=== fidelity / stability on {len(sel)} windows "
          f"({int(y_win[sel].sum())} attack, {int((~y_win[sel]).sum())} benign) ===")

    # Fidelity is measured on ANOMALOUS windows only.  "Which sensors explain
    # this decision?" presupposes there is evidence to explain: on a window that
    # scored at the floor there is nothing to delete and nothing to insert, and
    # including such windows just averages noise into both curves.  Stability and
    # cross-seed consistency keep the balanced sample, because an explanation
    # should be stable everywhere, not only where it is interesting.
    anom_sel = np.array([i for i in sel if y_win[i]], dtype=int)
    if len(anom_sel) == 0:
        anom_sel = sel[: max(1, len(sel) // 2)]
    print(f"  fidelity on {len(anom_sel)} anomalous window(s); "
          f"stability on the full balanced sample")

    exps, Zs, attrs, attrs_res = [], [], [], []
    for i in sel:
        Zw = Zw_all[i][None]
        ex = explain_window(model, bundle, Zw, index=int(i) * win,
                            label=int(y_win[i]), mode="all", weights=wts,
                            rule_stats=rule_stats, device=a.device)
        exps.append(ex)
        Zs.append(Zw)
        attrs.append(np.abs(ex.feature_attr))
        attrs_res.append(attribution_residual(ex))

    gaps = np.array([abs(e.check()["feature_gap"]) for e in exps])
    results["additivity_max_gap"] = float(gaps.max())
    print(f"  additivity: max |Σ feature_attr − composite| = {gaps.max():.2e}")

    t0 = time.time()
    # One clean reference window per target, shared by both attributions and by
    # the random control, so every fidelity number is measured against the same
    # substitution and the comparison is paired.
    pos = [k for k, i in enumerate(sel) if i in set(anom_sel.tolist())]
    Zs_f = [Zs[k] for k in pos]
    at_f = [attrs[k] for k in pos]
    ar_f = [attrs_res[k] for k in pos]
    refs = clean_reference_windows(bundle, win, len(Zs_f), a.seed)
    fid = fidelity(model, bundle, Zs_f, at_f, mode="all", device=a.device,
                   seed=a.seed, weights=wts, references=refs)
    fid_res = fidelity(model, bundle, Zs_f, ar_f, mode="all", device=a.device,
                       seed=a.seed, weights=wts, references=refs)
    print(f"  fidelity ({time.time() - t0:.0f}s)")
    print(f"    composite attribution: comprehensiveness {fid['comp']:+.4f} "
          f"(gain over random {fid['comprehensiveness_gain']:+.4f})   "
          f"sufficiency {fid['suff']:+.4f} (gain {fid['sufficiency_gain']:+.4f})")
    print(f"    |residual| attribution: comprehensiveness {fid_res['comp']:+.4f} "
          f"(gain {fid_res['comprehensiveness_gain']:+.4f})   "
          f"sufficiency {fid_res['suff']:+.4f} (gain {fid_res['sufficiency_gain']:+.4f})")
    results["fidelity"] = {"composite": fid, "residual_baseline": fid_res}
    plot_fidelity(fid, fid_res, os.path.join(out_dir, "fidelity.png"))

    t0 = time.time()

    def explain_fn(Zw):
        e = explain_window(model, bundle, np.ascontiguousarray(Zw, dtype=np.float32),
                           mode="all", weights=wts, rule_stats=rule_stats,
                           device=a.device)
        return np.abs(e.feature_attr)

    stab = stability(explain_fn, Zs[:a.n_stability], attrs[:a.n_stability],
                     n_probe=6, eps=0.05, k=5, seed=a.seed)
    print(f"  stability ({time.time() - t0:.0f}s): Lipschitz mean "
          f"{stab['lipschitz_mean']:.3f} max {stab['lipschitz_max']:.3f}   "
          f"neighbourhood ρ {stab['neighbourhood_rho']:.3f} "
          f"± {stab.get('neighbourhood_rho_std', float('nan')):.3f}")
    results["stability"] = stab

    # attribution agreement between the two attributions, as context for both
    rhos = [spearman(a1, a2) for a1, a2 in zip(attrs, attrs_res)]
    results["attr_vs_residual_rho"] = float(np.nanmean(rhos))
    print(f"  composite vs |residual| attribution: mean Spearman ρ "
          f"{np.nanmean(rhos):.3f}")

    # ── 4. confidence, at BOTH operating points ─────────────────────────────
    # The calibrated threshold is the deployable one, but on SWaT it sits far
    # below where the drift of §IV-2-E has pushed the benign test distribution,
    # so the alarm rate is ~90 % and every confidence statistic is dominated by
    # that rather than by the confidence design.  The anomaly-ratio operating
    # point (the literature's transductive rule) puts the alarm rate near the
    # attack rate, which is where a confidence signal can actually be judged.
    # Both are reported; neither is presented as the other.
    x_z = Ztest[r["index"]]
    cal = bundle.calib_all
    ops = {"calibrated": (float(cal.threshold(wts, "percentile", sc.get("q", 99.5))),
                          pred, r["composite"], r["contrib"])}
    # The anomaly-ratio operating point is placed on the **z** composite: the
    # rule is a percentile of the score, which needs the score to be continuous,
    # and the deployed fusion saturates (measured here: alarm rate 0.00 %, every
    # cell of the confusion matrix empty but one).
    s_z = cal.composite(r["terms"], wts, fusion="z")
    ho_z = cal.composite(cal.holdout_terms, wts, fusion="z")
    ar = 0.5 if a.plant == "swat" else 1.0
    thr_ar = float(np.percentile(np.concatenate([ho_z, s_z]), 100 - ar))
    ops[f"anomaly_ratio_{ar}"] = (thr_ar, s_z > thr_ar, s_z,
                                  cal.contributions(r["terms"], wts, fusion="z"))

    results["confidence"] = {}
    for op_name, (thr_op, pred_op, s_op, contrib_op) in ops.items():
        if pred_op.mean() in (0.0, 1.0):
            print(f"\n[skip] confidence @ {op_name}: alarm rate {pred_op.mean():.0%} "
                  f"leaves the confusion matrix degenerate")
            continue
        # The confidence model must be calibrated on the SAME composite the
        # operating point lives on — the margin factor is a distance from the
        # threshold in units of that composite's own spread.
        # The anomaly-ratio point lives on the z composite, which is unbounded,
        # so it gets no attainable range and falls back to the spread-based
        # margin; the calibrated point lives on the deployed (bounded) fusion and
        # carries its floor/ceiling.  Passing the wrong pair here would reproduce
        # exactly the asymmetry this margin exists to remove.
        is_ar = op_name.startswith("anomaly_ratio")
        ho_op = ho_z if is_ar else cm.holdout_composite
        m_ = float(np.median(ho_op))
        bounds = (None, None) if is_ar else (cm.floor, cm.ceiling)
        cm_op = ConfidenceModel(
            threshold=thr_op,
            scale=max(float(np.median(np.abs(ho_op - m_))) * 1.4826, 1e-9),
            holdout_composite=np.asarray(ho_op, dtype=np.float32),
            dwell=cm.dwell, z_clip=cm.z_clip,
            floor=bounds[0], ceiling=bounds[1],
            margin_mode=cm.margin_mode, corrob_mode=cm.corrob_mode)
        c = cm_op.score(s_op, contrib_op, pred_op, x_z)
        print(f"\n=== decision confidence @ {op_name} "
              f"(threshold {thr_op:.2f}, alarm {pred_op.mean():.2%}) ===")
        print(selective_report(c["confidence"], pred_op, y, coverage=0.9))
        rc = risk_coverage(c["confidence"], pred_op, y)
        results["confidence"][op_name] = {
            "threshold": thr_op, "alarm_rate": float(pred_op.mean()),
            "breakdown": confidence_breakdown(c["confidence"], pred_op, y),
            "risk_coverage": rc,
            "component_means": {k: float(np.mean(c[k])) for k in
                                ("margin", "corroboration", "persistence",
                                 "support", "confidence")}}
        plot_confidence(c["confidence"], pred_op, y.astype(bool), c, rc,
                        os.path.join(out_dir, f"confidence_{op_name}.png"))

    with open(os.path.join(out_dir, "xai_metrics.json"), "w") as f:
        json.dump(results, f, indent=2, default=float)
    print(f"\n[saved] {out_dir}/xai_metrics.json and figures")


if __name__ == "__main__":
    main()

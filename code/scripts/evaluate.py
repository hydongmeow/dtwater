"""
scripts/evaluate.py
===================
Score a trained run against the real SWaT / WADI attack test sets and write one
JSON of results per (run, plant).

    python scripts/evaluate.py --run checkpoints/A5_full_s0 --plants swat wadi \
        --out reports/raw/A5_full_s0.json

What is reported, and why all of it
------------------------------------
``auroc`` / ``pr_auc``      threshold-free, computed on the composite.  These are
                           the numbers that do not depend on where the threshold
                           was put, so they are the fair comparison between arms.

``point`` P / R / F1        at the CALIBRATED threshold (a percentile of the
                           composite on held-out normal — never on the test
                           set).  This is what an operator's console would
                           actually experience.

``pa`` P / R / F1           point-adjusted: if any point inside a ground-truth
                           segment is flagged, the whole segment counts as
                           detected.  This is the convention AnomalyTransformer,
                           OmniAnomaly, USAD and THOC report, and the reason
                           their SWaT/WADI F1 sits near 0.9.  Quoted so our
                           numbers are comparable with published tables — never
                           as the headline on its own.

``pak20`` P / R / F1        point-adjusted only if ≥20 % of the segment is
                           flagged (Kim et al., AAAI 2022).  Much harder to
                           game than PA and the fairest of the three.

``best_f1``                 best F1 over a threshold sweep ON THE TEST SET.  An
                           upper bound, not a deployable number; reported
                           because published tables use it, and always beside
                           the calibrated-threshold value.

``event_recall``            fraction of attack segments that raised at least one
                           alarm.  For an ICS operator this is often the real
                           objective, and unlike PA it cannot be inflated by
                           segment length.

``ablation``                the same composite re-scored with individual terms
                           switched off, on the SAME checkpoint.  This separates
                           "the physics term helps" from "the model trained with
                           the physics term helps", which the arm grid alone
                           cannot.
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

from baseline_eval import pr_auc, roc_auc                                 # noqa: E402
from twin.confidence import (ConfidenceModel, confidence_breakdown,       # noqa: E402
                             risk_coverage)
from twin.eval_metrics import (all_metrics, segments, sweep_best,
                               sweep_best_full)           # noqa: E402
from twin.pipeline import ARMS, load_run                                  # noqa: E402
from twin.validation import DEFAULT_FUSION, fusion_for                    # noqa: E402


@torch.no_grad()
def masked_neighbour_skill(model, bundle, plant: str, device="cpu",
                           mask_ratio: float = 0.15, batch: int = 32,
                           max_windows: int = 400, seed: int = 12345) -> dict:
    """The graph branch's own objective on HELD-OUT normal windows.

    ``skill = 1 - MSE / MSE_0`` against the trivial "predict the training mean"
    baseline, which on z-scored data is ~1.0 by construction. The mask draw is
    pinned, so every arm is scored on exactly the same hidden sensors and the
    numbers are comparable across arms and seeds.

    Held-out normal rather than test: this measures whether the graph encodes
    the plant's *normal* dependency structure, which is what the base graph is
    supposed to supply. Measuring it on the attack period would confound that
    with how the structure breaks under attack.
    """
    from twin.data import windows
    Zw = windows(bundle.pd.z(bundle.pd.holdout), model.win)[:max_windows]
    if len(Zw) == 0:
        return {}
    torch.manual_seed(seed)
    tot = base = n = 0.0
    for i in range(0, len(Zw), batch):
        xb = torch.from_numpy(Zw[i:i + batch]).to(device)
        loss, _ = model.masked_neighbour_loss(xb, plant, mask_ratio)
        tot += float(loss) * len(xb)
        base += float(xb.pow(2).mean()) * len(xb)
        n += len(xb)
    mse, mse0 = tot / max(n, 1), base / max(n, 1)
    return {"masked_neighbour_mse": mse, "masked_neighbour_baseline": mse0,
            "masked_neighbour_skill": 1.0 - mse / max(mse0, 1e-12),
            "masked_neighbour_windows": int(len(Zw))}


def _training_summary(run, cfg) -> dict:
    """Effective training length, read off the checkpoint's saved history."""
    h = (run.get("hist") or {}).get("holdout") or []
    if not h:
        return {"epochs_run": None, "best_epoch": None, "best_holdout": None,
                "early_stopped": None, "epochs_budget": getattr(cfg, "epochs", None),
                "patience": getattr(cfg, "patience", None)}
    h = [float(x) for x in h]
    budget = getattr(cfg, "epochs", None)
    return {"epochs_run": len(h),
            "best_epoch": int(np.argmin(h)) + 1,       # 1-based, matches the log
            "best_holdout": min(h),
            "early_stopped": (budget is not None and len(h) < int(budget)),
            "epochs_budget": budget,
            "patience": getattr(cfg, "patience", None)}


def evaluate_plant(run, plant: str, mode: str = "all", device="cpu",
                   with_confidence: bool = True, verbose: bool = True,
                   margin_mode: str = "range",
                   corrob_mode: str = "symmetric") -> dict:
    model, bundle = run["model"], run["bundles"][plant]
    cfg = run["cfg"]
    det = bundle.detector(model, device)
    t0 = time.time()
    r = det.score_series(bundle.pd.test, mode=mode)
    y = np.asarray(bundle.pd.y_test)[r["index"]].astype(int)
    s = r["composite"]
    thr = float(r["threshold"])
    pred = np.asarray(r["alarm"]).astype(bool)
    segs = segments(y)

    res = {
        "plant": plant, "mode": mode, "n_points": int(len(y)),
        "attack_rate": float(y.mean()), "n_segments": len(segs),
        "threshold": thr, "score_time_s": round(time.time() - t0, 1),
        "auroc": float(roc_auc(s, y)), "pr_auc": float(pr_auc(s, y)),
    }
    m = all_metrics(pred, y, segs)
    res.update({
        "point": {"precision": m["precision"], "recall": m["recall"], "f1": m["f1"]},
        "pa": {"precision": m["pa_precision"], "recall": m["pa_recall"], "f1": m["pa_f1"]},
        "pak20": {"precision": m["pak_precision"], "recall": m["pak_recall"],
                  "f1": m["pak_f1"]},
        "event_recall": m["event_recall"], "alarm_rate": m["alarm_rate"],
    })
    sb_pt = sweep_best_full(s, y, k=None)
    sb_pa = sweep_best_full(s, y, k=0.0)
    sb_pak = sweep_best_full(s, y, k=20.0)
    # Flat keys kept for the existing tables; the nested blocks add the precision
    # and recall at that same threshold, which is what a literature-style
    # P/R/F1 row needs and what the flat form could never supply.
    res["best_f1"] = {"point": sb_pt["f1"], "pa": sb_pa["f1"], "pak20": sb_pak["f1"],
                      "alarm_rate_point": sb_pt["alarm_rate"],
                      "alarm_rate_pa": sb_pa["alarm_rate"],
                      "alarm_rate_pak20": sb_pak["alarm_rate"],
                      "point_full": sb_pt, "pa_full": sb_pa, "pak20_full": sb_pak}

    # ── second operating point: the literature's anomaly-ratio rule ─────────
    # The AnomalyTransformer line of work sets the threshold at the (100 − r)-th
    # percentile of the scores on train ∪ test.  That is TRANSDUCTIVE — it reads
    # the test scores — so it is not a deployable rule, but it is the rule every
    # published SWaT / WADI table uses, and P/R/F1 quoted against a different
    # rule are not comparable to them.  Both are reported: the calibrated one
    # above is what an operator would get, this one is what the literature means.
    cal0 = bundle.calib_all if mode == "all" else bundle.calib_last
    sc0 = bundle.scoring or {}
    w0 = {"mae": sc0.get("w_mae", 0.0), "pc": sc0.get("w_pc", 0.0),
          "gd": sc0.get("w_gd", 0.0)}
    #
    # Computed on the **z** composite, not the default one.  The anomaly-ratio
    # rule places the threshold at a percentile of the score, which needs the
    # score to be continuous; a saturating fusion pins most of the test period at
    # the maximum, every high percentile lands on that same value, and `s > tau`
    # selects nothing (measured: alarm rate 0.0 %, F1 0.000 at every ratio).
    # The published tables this exists to be comparable with all use a continuous
    # reconstruction score, so z is also the like-for-like choice.
    s_z = cal0.composite(r["terms"], w0, fusion="z")
    s_ho = cal0.composite(cal0.holdout_terms, w0, fusion="z")
    ar = 0.5 if plant == "swat" else 1.0                  # the released defaults
    res["anomaly_ratio"] = {"_fusion": "z"}
    for r_ in (ar, 1.0, 2.0, 5.0):
        thr_ar = float(np.percentile(np.concatenate([s_ho, s_z]), 100 - r_))
        mm = all_metrics(s_z > thr_ar, y, segs)
        res["anomaly_ratio"][f"r={r_}"] = {
            "threshold": thr_ar, "precision": mm["precision"], "recall": mm["recall"],
            "f1": mm["f1"], "pa_precision": mm["pa_precision"],
            "pa_recall": mm["pa_recall"], "pa_f1": mm["pa_f1"],
            "pak_precision": mm["pak_precision"], "pak_recall": mm["pak_recall"],
            "pak_f1": mm["pak_f1"], "alarm_rate": mm["alarm_rate"],
            "event_recall": mm["event_recall"]}

    # ── per-term detection power ────────────────────────────────────────────
    # Each term scored ALONE, on its own z-scale.  This is the table that says
    # which evidence channel is actually doing the work, and it is not
    # recoverable from the composite: a term can be the strongest detector and
    # still be invisible in the sum if another term's benign drift is larger
    # (measured on SWaT: pc is the best single term at AUROC 0.852 while
    # contributing +1.7 sigma against mse's +228).
    terms = r["terms"]
    cal = bundle.calib_all if mode == "all" else bundle.calib_last
    sc = bundle.scoring or {}
    full = {"mae": sc.get("w_mae", 0.0), "pc": sc.get("w_pc", 0.0), "gd": sc.get("w_gd", 0.0)}
    per_term = {}
    for t in ("mse", "mae", "pc", "gd"):
        v = np.asarray(terms[t])
        if float(v.std()) < 1e-12:
            continue
        per_term[t] = {
            "auroc": float(roc_auc(v, y)), "pr_auc": float(pr_auc(v, y)),
            "holdout_mean": float(np.mean(cal.holdout_terms[t])),
            "holdout_std": float(np.std(cal.holdout_terms[t])),
            # how far BENIGN test rows sit from the calibration distribution:
            # the drift that decides whether a calibrated threshold survives
            "benign_shift_sigma": float((v[y == 0].mean() - np.mean(cal.holdout_terms[t]))
                                        / (np.std(cal.holdout_terms[t]) + 1e-9)),
        }
    res["per_term"] = per_term

    # ── fusion comparison: rank vs z, same terms, same checkpoint ───────────
    # The two differ only in how the per-term evidence is put on a common scale
    # before summing (validation.FUSIONS).  Reported side by side because the
    # difference is large and is the practical consequence of the drift finding,
    # not a hyper-parameter choice.
    # ── common scoring: every arm judged by the SAME rule ───────────────────
    # The arm-matched score above gives an original-loss arm w_pc = 0, which is
    # what that configuration *is* — but it makes a cross-arm comparison answer
    # two questions at once ("is the model better?" and "is the physics term in
    # the score?"), and under a bounded fusion the handicap is severe: with no
    # drift-stable term every remaining term saturates and the composite goes
    # flat (measured on A3: AUROC 0.577 against 0.814 under z).
    #
    # The physics residual is computed on OBSERVATIONS, so it is available for
    # every checkpoint regardless of how that checkpoint was trained.  Scoring
    # every arm with identical weights therefore isolates the model, which is
    # the quantity the arm grid exists to measure.  Both are reported; neither
    # is presented as the other.
    # w_gd = 0 for EVERY arm, including the ones that have a graph branch.  An
    # arm without a branch has no gd term at all, so giving the graph arms one
    # does not compare like with like: measured on SWaT, A1 scores F1 0.700
    # under {mse, mae, pc} while A5 scores 0.637 under {mse, mae, pc, gd} — and
    # the entire gap is that gd is drift-saturated exactly like mse, so it adds
    # a near-constant with a noisy tail and nothing else.  That is a real result
    # about the gd *score term* (see the `no_gd` ablation row), but it is not a
    # statement about the models, which is what this table is for.
    #
    # With w_gd = 0 the composite is identical across arms and the only thing
    # that differs is the model's own reconstruction — which is precisely where
    # the graph branch acts, through the fused output.
    common = {"mae": 0.1, "pc": 1.0, "gd": 0.0}
    # The common table must be common in EVERY respect, fusion included: the
    # common weights carry w_pc = 1, so the bounded fusion is supportable for
    # every arm, and letting each arm keep its own would put the comparison back
    # where it started.
    c_common = cal.composite(terms, common, fusion=DEFAULT_FUSION)
    thr_c = cal.threshold(common, "percentile", sc.get("q", 99.5),
                          fusion=DEFAULT_FUSION)
    mmc = all_metrics(c_common > thr_c, y, segs)
    bfc, _ = sweep_best(c_common, y, k=None)
    res["common_scoring"] = {
        "weights": {"mse": 1.0, **common}, "fusion": DEFAULT_FUSION,
        "threshold": float(thr_c), "auroc": float(roc_auc(c_common, y)),
        "pr_auc": float(pr_auc(c_common, y)), "precision": mmc["precision"],
        "recall": mmc["recall"], "f1": mmc["f1"],
        "pa_precision": mmc["pa_precision"], "pa_recall": mmc["pa_recall"],
        "pa_f1": mmc["pa_f1"], "pak_precision": mmc["pak_precision"],
        "pak_recall": mmc["pak_recall"], "pak_f1": mmc["pak_f1"],
        "alarm_rate": mmc["alarm_rate"], "event_recall": mmc["event_recall"],
        "best_f1_point": bfc}

    res["arm_fusion"] = fusion_for(sc)
    res["fusion"] = {}
    for f in ("rank", "soft", "z"):
        c = cal.composite(terms, full, fusion=f)
        thr_f = cal.threshold(full, "percentile", sc.get("q", 99.5), fusion=f)
        mm = all_metrics(c > thr_f, y, segs)
        bf, _ = sweep_best(c, y, k=None)
        res["fusion"][f] = {
            "auroc": float(roc_auc(c, y)), "pr_auc": float(pr_auc(c, y)),
            "threshold": float(thr_f), "precision": mm["precision"],
            "recall": mm["recall"], "f1": mm["f1"], "pa_f1": mm["pa_f1"],
            "pak_f1": mm["pak_f1"], "alarm_rate": mm["alarm_rate"],
            "event_recall": mm["event_recall"], "best_f1_point": bf}

    # ── term ablation on the same checkpoint ────────────────────────────────
    # Run on the **z** composite.  The ablation asks what each term contributes
    # to the RANKING, and z is the only fusion under which a single term keeps
    # its own ordering: under a saturating fusion an "mse only" row reports 0.578
    # for a term whose own AUROC is 0.817, which is a fact about the transform
    # rather than about the term.  What the transform does is reported separately
    # in `fusion`, and the deployed configuration in `common_scoring`.
    abl = {"_fusion": "z"}
    for name, w in (("mse_only", {"mse": 1, "mae": 0, "pc": 0, "gd": 0}),
                    ("pc_only", {"mse": 0, "mae": 0, "pc": 1, "gd": 0}),
                    ("gd_only", {"mse": 0, "mae": 0, "pc": 0, "gd": 1}),
                    ("no_pc", {**full, "pc": 0}),
                    ("no_gd", {**full, "gd": 0}),
                    ("no_mae", {**full, "mae": 0}),
                    ("with_pc", {**full, "pc": max(full["pc"], 1.0)}),
                    ("full", full)):
        c = cal.composite(terms, w, fusion="z")
        thr_w = cal.threshold(w, "percentile", sc.get("q", 99.5), fusion="z")
        mm = all_metrics(c > thr_w, y, segs)
        abl[name] = {"auroc": float(roc_auc(c, y)), "pr_auc": float(pr_auc(c, y)),
                     "f1": mm["f1"], "pa_f1": mm["pa_f1"], "pak_f1": mm["pak_f1"],
                     "precision": mm["precision"], "recall": mm["recall"],
                     "alarm_rate": mm["alarm_rate"], "event_recall": mm["event_recall"],
                     "weights": {k: float(v) for k, v in w.items()}}
    res["ablation"] = abl

    # ── threshold survival ──────────────────────────────────────────────────
    # The operational form of the drift finding.  A threshold is fixed on the
    # holdout and then never touched again (§III-B: a passive monitor cannot be
    # recalibrated against ground truth in the field), so what matters is whether
    # the FALSE-ALARM rate it was calibrated to still holds later.
    #
    # Measured on BENIGN test points only, in chronological blocks: block b's
    # value is the fraction of genuinely-normal points in it that the fixed
    # threshold flags.  A drift-free detector holds near its calibrated target
    # (100 - q)%; a drifting one climbs away from it and never comes back.
    #
    # This is not another accuracy metric.  It is the quantity that decides
    # whether the alarm console is usable a month after commissioning.
    ben = (y == 0)
    n_blocks = 10
    surv = []
    if ben.sum() > n_blocks:
        idx = np.flatnonzero(ben)
        for blk in np.array_split(idx, n_blocks):
            surv.append(float(pred[blk].mean()))
    res["threshold_survival"] = {
        "target_fpr": 1.0 - sc.get("q", 99.5) / 100.0,
        "benign_alarm_rate_by_block": surv,
        "benign_alarm_rate_overall": float(pred[ben].mean()) if ben.any() else float("nan"),
        "first_block": surv[0] if surv else float("nan"),
        "last_block": surv[-1] if surv else float("nan"),
        "worst_block": max(surv) if surv else float("nan"),
    }

    # ── graph diagnostics ───────────────────────────────────────────────────
    # Two numbers the base-graph ablation turns on, neither recoverable from the
    # detection metrics:
    #
    #  * `graph_share` — the realised RMS of the fused graph contribution against
    #    the transformer's own state, accumulated over the whole scoring pass.
    #    Says the branch is loud; does NOT say it is useful.
    #  * `masked_neighbour_skill` — 1 - MSE/MSE_0 on the branch's own objective,
    #    with the hidden sensors PINNED so every arm is scored on the same ones.
    #    This is the quantity the base graph has been shown to move: a graph that
    #    links genuinely dependent sensors makes rebuilding a hidden channel from
    #    its neighbours easier, and it ranks the constructions whether or not
    #    detection moves. It is the honest way to answer "does the correlation
    #    base graph carry information?" when A2 and A3 land within seed noise.
    if model.has_graph(plant):
        gstats = model.meters[plant].stats(model.d_model)
        g = {"graph_share": gstats["graph_share"], "rms_graph": gstats["rms_graph"],
             "rms_transformer": gstats["rms_at"], "graph_entropy": gstats["entropy"],
             "gamma_mean": float(model.fusion[plant].gamma.mean()),
             "gamma_max": float(model.fusion[plant].gamma.max())}
        g.update(masked_neighbour_skill(model, bundle, plant, device))
        res["graph"] = g

    # ── confidence ──────────────────────────────────────────────────────────
    if with_confidence:
        cm = ConfidenceModel.fit(cal, full, q=sc.get("q", 99.5), dwell=30,
                                 z_clip=bundle.pd.Z_CLIP, fusion=cal.fusion,
                                 margin_mode=margin_mode, corrob_mode=corrob_mode)
        contrib = r["contrib"]
        x_z = bundle.pd.z(bundle.pd.test)[r["index"]]
        c = cm.score(s, contrib, pred, x_z)
        res["confidence"] = {
            "breakdown": confidence_breakdown(c["confidence"], pred, y),
            "risk_coverage": risk_coverage(c["confidence"], pred, y),
            "component_means": {k: float(np.mean(c[k])) for k in
                                ("margin", "corroboration", "persistence",
                                 "support", "confidence")},
        }

    if verbose:
        print(f"[{plant}] AUROC {res['auroc']:.4f}  PR-AUC {res['pr_auc']:.4f}  "
              f"| point F1 {m['f1']:.4f} (P {m['precision']:.3f} R {m['recall']:.3f})  "
              f"| PA F1 {m['pa_f1']:.4f}  PA%20 F1 {m['pak_f1']:.4f}  "
              f"| best F1 pt {sb_pt['f1']:.4f}  | event-recall {m['event_recall']:.3f}  "
              f"| alarm rate {m['alarm_rate']:.2%}")
        print(f"[{plant}] per-term AUROC: " + "  ".join(
            f"{t}={v['auroc']:.4f}(benign-shift {v['benign_shift_sigma']:+.1f}s)"
            for t, v in per_term.items()))
        print(f"[{plant}] ablation: " + "  ".join(
            f"{k}=AUROC {v['auroc']:.4f}/F1 {v['f1']:.3f}"
            for k, v in abl.items() if isinstance(v, dict)))
        _ar = res["anomaly_ratio"]
        _ts = res["threshold_survival"]
        print(f"[{plant}] threshold survival on BENIGN points (target FPR "
              f"{_ts['target_fpr']:.2%}): overall {_ts['benign_alarm_rate_overall']:.2%}  "
              f"first block {_ts['first_block']:.2%} -> last {_ts['last_block']:.2%}  "
              f"worst {_ts['worst_block']:.2%}")
        _c = res["common_scoring"]
        print(f"[{plant}] COMMON scoring (all arms identical, fusion={_c['fusion']}): "
              f"AUROC {_c['auroc']:.4f}  PR {_c['pr_auc']:.4f}  F1 {_c['f1']:.3f}  "
              f"PA {_c['pa_f1']:.3f}  PAK {_c['pak_f1']:.3f}  alarm {_c['alarm_rate']:.1%}  "
              f"bestF1 {_c['best_f1_point']:.4f}")
        print(f"[{plant}] fusion: " + "  ".join(
            f"{k}=AUROC {v['auroc']:.4f}/F1 {v['f1']:.3f}/PA {v['pa_f1']:.3f}(alarm {v['alarm_rate']:.1%})"
            for k, v in res["fusion"].items()))
        print(f"[{plant}] anomaly-ratio thresholds: " + "  ".join(
            f"{k}: F1 {v['f1']:.3f} PA {v['pa_f1']:.3f} PAK {v['pak_f1']:.3f} "
            f"(alarm {v['alarm_rate']:.1%})"
            for k, v in _ar.items() if isinstance(v, dict)))
        if model.has_graph(plant):
            print(model.contribution_report(plant))
            _g = res.get("graph", {})
            if "masked_neighbour_skill" in _g:
                print(f"[{plant}] masked-neighbour skill on held-out normal: "
                      f"{_g['masked_neighbour_skill']:+.4f}  "
                      f"(MSE {_g['masked_neighbour_mse']:.5f} vs predict-mean "
                      f"{_g['masked_neighbour_baseline']:.5f}) "
                      f"-- COMPARE ACROSS BASE GRAPHS")
        if with_confidence:
            from twin.confidence import selective_report
            print(selective_report(c["confidence"], pred, y, coverage=0.9))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--plants", nargs="+", default=None)
    ap.add_argument("--mode", default="all", choices=["all", "last"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-confidence", action="store_true")
    ap.add_argument("--margin-mode", default="range", choices=("range", "spread"),
                    help="confidence margin: per-side range, or symmetric spread")
    ap.add_argument("--corrob-mode", default="symmetric",
                    choices=("symmetric", "alarm_gated"),
                    help="apply corroboration to benign calls, or pin it to 1")
    a = ap.parse_args()

    run = load_run(a.run, a.device)
    run["model"].reset_meters()
    plants = a.plants or list(run["bundles"])
    cfg = run["cfg"]
    out = {"run": a.run, "mode": a.mode,
           "config": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                      for k, v in cfg.__dict__.items()},
           "params": run["model"].n_params(), "plants": {},
           # How long training ACTUALLY ran. `config.epochs` is only the budget:
           # with a patience below the budget, early stopping makes the effective
           # length vary per seed, and the weights restored are those of
           # `best_epoch`, not the last one. This lives in the checkpoint's hist
           # and nowhere else, so it has to be copied out before the checkpoint
           # is deleted or the comparison between budgets is uninterpretable.
           "training": _training_summary(run, cfg)}
    for p in plants:
        out["plants"][p] = evaluate_plant(run, p, a.mode, a.device,
                                          not a.no_confidence,
                                          margin_mode=a.margin_mode,
                                          corrob_mode=a.corrob_mode)
    path = a.out or os.path.join("reports/raw", os.path.basename(a.run.rstrip("/\\")) + ".json")
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=float)
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()

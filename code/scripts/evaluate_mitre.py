"""
scripts/evaluate_mitre.py
==========================
Per-technique evaluation of the composite detector against the MITRE ATT&CK for
ICS attack module (`twin/mitreattacks.py`), implementing the protocol described
in `docs/MITRE_ICS_ATTACK_MAPPING.md` §7.  This is the script that was missing:
`scripts/evaluate.py` scores the composite against native attacks and one
ad-hoc campaign (`attacks.random_attack_campaign`); nothing previously ran the
per-technique statistics the MITRE mapping doc promises.

Two complementary passes
-------------------------
A. STATISTICAL  (`--trials` repeats)
   Each repeat calls `mitreattacks.random_mitre_campaign(twin, steps, n_attacks=10)`,
   which instantiates every one of the ten injectable process techniques exactly
   once (randomised target / parameters / timing), spread evenly over `--steps`
   seconds so no two techniques' scoring windows overlap.  The whole run is
   scored once online (`Detector.score_series(..., mode="last")`), then each
   attack's own window (± margins) is analysed in isolation:
       AUROC / PR-AUC (threshold-free), point-wise + PA%20 precision/recall/F1
       at the CALIBRATED threshold, detection delay, the composite's peak point
       and which term (mse/mae/pc) dominated it, and the impact techniques
       actually observed in the twin's true state (`MitreAttack.impacts`) with
       an approximate time-to-impact.
   Results are aggregated per technique across trials (median + IQR) into
   `technique_summary.csv` — this is the table for the paper (F4 / T3).

B. CASE STUDIES  (the ten named kill chains from `mitreattacks.scenario_library`)
   Each is run once with its full precursor -> process -> impact narrative
   (`MitreCampaign.report`) and exported as an ATT&CK Navigator layer, for a
   qualitative table / figure distinct from the statistical one.

Usage
-----
    python scripts/evaluate_mitre.py --run checkpoints/run --plant swat
    python scripts/evaluate_mitre.py --run checkpoints/run --plant wadi \
        --trials 10 --steps 9000 --out-dir reports/mitre_wadi

Honesty notes (read before quoting numbers in the paper)
----------------------------------------------------------
* This evaluates the composite against TWIN-INJECTED techniques, calibrated
  against the REAL holdout threshold (`source="real"`, the bundle's default).
  `validation.calibrate_on_twin` documents a 2-3x gap between twin-clean and
  real-clean composite distributions; if that gap is not closed, expect this
  script's detection rates to look better than they would with a
  twin-consistent threshold — report which calibration was used.
* Native-attack results (per real SWaT/WADI attack number, `SWAT_NATIVE_TECHNIQUES`)
  are NOT reproduced here: PlantData only carries a binary y_test, not attack
  identity/timing, so grouping native segments by technique needs the official
  attack timing sheet (out of scope for this script). Use `scripts/evaluate.py`
  / `scripts/score_autopsy.py` for native-attack numbers and report them
  separately, not merged into this table.
* Time-to-impact here is a simplified re-scan of `MitreAttack.trace` (first
  second a bound is violated), not `MitreAttack.impacts`'s full logic (which
  also excludes excursions inherited from an earlier, overlapping attack).
  With techniques spaced out by `random_mitre_campaign`, inheritance should not
  occur, but it is not re-verified here.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch

from baseline_eval import pr_auc, roc_auc                                     # noqa: E402
from twin.eval_metrics import all_metrics                                     # noqa: E402
from twin.mitreattacks import (MitreAttack, TACTICS, TECHNIQUES,              # noqa: E402
                               random_mitre_campaign, scenario_library)
from twin.pipeline import load_run                                            # noqa: E402


# ── impact helpers (per-second, mirrors MitreAttack.impacts but incremental) ──

def first_impact_times(a: MitreAttack, twin) -> Dict[str, int]:
    """First second (relative to a.start) each observable impact condition holds,
    scanning a.trace incrementally.  Approximate — see module docstring."""
    out: Dict[str, int] = {}
    if not a.trace:
        return out
    seen_safe_start = {}
    for t, levels, thr in a.trace:
        for k, lv in levels.items():
            tk = twin.tanks.get(k)
            if tk is None:
                continue
            if k not in seen_safe_start:
                eps = 1e-3 * max(tk.hi - tk.lo, 1e-6)
                seen_safe_start[k] = (tk.LL <= lv <= tk.HH) and (tk.lo + eps < lv < tk.hi - eps)
            if not seen_safe_start[k]:
                continue                                   # excursion inherited, not this attack's
            if (lv > tk.HH or lv < tk.LL) and "T0880" not in out:
                out["T0880"] = t - a.start
            if (lv >= tk.hi - 1e-6 or lv <= tk.lo + 1e-6) and "T0879" not in out:
                out["T0879"] = t - a.start
    if len(a.baseline) > 30:
        base = float(np.mean(a.baseline)) + 1e-9
        for t, _, thr in a.trace:
            if thr < 0.7 * base and "T0828" not in out:
                out["T0828"] = t - a.start
            if thr < 0.1 * base and "T0826" not in out:
                out["T0826"] = t - a.start
    return out


# ── per-attack window analysis ─────────────────────────────────────────────────

def analyse_attack(a: MitreAttack, twin, t0: int, n: int, r: Dict, y: np.ndarray, win: int,
                   pre_margin: int, post_margin: int, grace: int, trial: int, source: str) -> Optional[Dict]:
    """r = Detector.score_series(..., mode='last') output for the WHOLE run this
    attack was part of. Isolates [start-pre_margin, end+max(post_margin,grace))."""
    start_idx, end_idx = a.start - t0, a.end - t0
    if start_idx < 0 or end_idx > n:
        return None                                        # attack fell outside the run (shouldn't happen)
    lo = max(start_idx - pre_margin, win - 1)
    hi = min(end_idx + max(post_margin, grace), n)
    if hi <= lo:
        return None
    pos = np.arange(lo, hi) - (win - 1)
    local_y = y[lo:hi].astype(bool)
    local_score = r["composite"][pos]
    local_alarm = r["alarm"][pos]

    auroc = roc_auc(local_score, local_y)
    prauc = pr_auc(local_score, local_y)
    m = all_metrics(local_alarm, local_y)

    delay = None
    win_lo, win_hi = max(start_idx, win - 1), min(end_idx + grace, n)
    for i in range(win_lo, win_hi):
        if r["alarm"][i - (win - 1)]:
            delay = i - start_idx
            break

    # Did an alarm land INSIDE the labelled segment [start, end)?
    #
    # `delay` above scans [start, end + grace), so an alarm that fires in the
    # grace window after the attack has ended still counts as detected.  A
    # point-adjusted recall promotes a segment only on a hit inside it, and y is
    # 1 only on [start, end) -- so a slow detector is "detected" while
    # contributing exactly 0 to PA-R.  That is why a per-technique detection rate
    # can sit ABOVE its PA-R with neither number being wrong.  Recording both
    # makes the two comparable instead of silently disagreeing; `detected` is the
    # operational question, `detected_in_segment` is the one PA answers.
    seg_hi = min(end_idx, n)
    detected_in_segment = bool(
        seg_hi > win_lo
        and np.asarray(r["alarm"])[np.arange(win_lo, seg_hi) - (win - 1)].any())

    peak_lo, peak_hi = max(start_idx, win - 1), min(end_idx, n)
    dominant, peak_val, peak_over = None, float("nan"), False
    if peak_hi > peak_lo:
        peak_pos = np.arange(peak_lo, peak_hi) - (win - 1)
        peak_scores = r["composite"][peak_pos]
        k = int(np.argmax(peak_scores))
        peak_val = float(peak_scores[k])
        peak_over = bool(peak_val > r["threshold"])
        contrib_here = {t: float(r["contrib"][t][peak_pos[k]])
                        for t in r["contrib"]}
        dominant = max(contrib_here, key=contrib_here.get)

    impacts_seen = a.impacts(twin)
    impacts_seen = {k: v for k, v in impacts_seen.items() if not k.startswith("_")}
    tti = first_impact_times(a, twin)

    return dict(trial=trial, technique=a.technique, technique_name=a.tech.name,
               tactic=a.tactic, tactic_name=TACTICS[a.tactic], targets=",".join(a.targets),
               start=a.start, duration=a.duration, source=source,
               auroc=auroc, pr_auc=prauc, precision=m["precision"], recall=m["recall"], f1=m["f1"],
               pa_precision=m["pa_precision"], pa_recall=m["pa_recall"],
               pa_f1=m["pa_f1"], pak_f1=m["pak_f1"], event_recall=m["event_recall"],
               alarm_rate=m["alarm_rate"], detected=delay is not None,
               detected_in_segment=detected_in_segment,
               detection_delay=delay, peak_score=peak_val, peak_over_threshold=peak_over,
               dominant_term=dominant, n_impacts=len(impacts_seen),
               impacts=";".join(sorted(impacts_seen)), time_to_impact_min=min(tti.values()) if tti else None)


# ── pass A: statistical, isolated-per-technique-per-trial ────────────────────

def run_statistical(bundle, det, plant: str, trials: int, steps: int, warmup: int, seed: int,
                    pre_margin: int, post_margin: int, grace: int, log=print) -> List[Dict]:
    rows: List[Dict] = []
    for trial in range(trials):
        s = seed + trial
        twin = copy.deepcopy(bundle.twin)
        twin.rng = np.random.default_rng(s)
        twin.reset(); twin.warmup(warmup)
        t0 = twin.t
        try:
            camp = random_mitre_campaign(twin, steps, n_attacks=10, seed=s)
            X, y = twin.run(steps, attacks=camp, return_labels=True)
        except Exception as e:                              # a plant-specific edge case; skip, don't crash
            log(f"  [trial {trial}] skipped ({type(e).__name__}: {e})")
            continue
        r = det.score_series(X, mode="last")
        for a in camp:
            try:
                row = analyse_attack(a, twin, t0, steps, r, y, det.win, pre_margin, post_margin, grace,
                                     trial, source="isolated")
            except Exception as e:
                log(f"  [trial {trial}] {a.technique} analysis failed ({type(e).__name__}: {e})")
                continue
            if row is not None:
                rows.append(row)
        log(f"  [trial {trial}] {len([x for x in camp])} techniques scored")
    return rows


# ── pass B: case-study kill chains ────────────────────────────────────────────

def run_scenarios(bundle, det, plant: str, steps: int, warmup: int, seed: int,
                  pre_margin: int, post_margin: int, grace: int, out_dir: str, log=print) -> List[Dict]:
    rows: List[Dict] = []
    twin = copy.deepcopy(bundle.twin)
    twin.rng = np.random.default_rng(seed)
    twin.reset(); twin.warmup(warmup)
    t0 = twin.t
    scenarios = scenario_library(twin, t0=t0)
    layers = []
    for camp in scenarios:
        tw = copy.deepcopy(twin)
        X, y = camp.run(tw, steps)
        r = det.score_series(X, mode="last")
        log("\n" + camp.report(tw))
        for a in camp.attacks:
            row = analyse_attack(a, tw, t0, steps, r, y, det.win, pre_margin, post_margin, grace,
                                 trial=0, source=f"scenario:{camp.name}")
            if row is not None:
                row["scenario"] = camp.name
                rows.append(row)
                log(f"    -> detected={row['detected']} delay={row['detection_delay']} "
                    f"peak={row['peak_score']:.2f} (thr={r['threshold']:.2f}) dominant={row['dominant_term']}")
        layer_path = os.path.join(out_dir, f"navigator_{camp.name}.json")
        camp.save_layer(layer_path, tw)
        layers.append(camp.navigator_layer_with_impacts(tw))
    merged: Dict[str, dict] = {}
    for layer in layers:
        for t in layer["techniques"]:
            cur = merged.get(t["techniqueID"])
            if cur is None or t["score"] > cur["score"]:
                merged[t["techniqueID"]] = t
    merged_layer = {"name": f"mitre-eval-{plant}-merged",
                    "versions": {"attack": "19", "navigator": "5.1.0", "layer": "4.5"},
                    "domain": "ics-attack", "description": f"all scenarios exercised for {plant}",
                    "techniques": list(merged.values())}
    with open(os.path.join(out_dir, "navigator_merged.json"), "w") as f:
        json.dump(merged_layer, f, indent=2)
    return rows


# ── summary + coverage ─────────────────────────────────────────────────────────

def summarize(rows: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    out = []
    for (tid, name, tactic), g in df.groupby(["technique", "technique_name", "tactic_name"]):
        num = lambda c: g[c].dropna().astype(float)
        out.append(dict(
            technique=tid, technique_name=name, tactic=tactic, n=len(g),
            detection_rate=float(g["detected"].mean()),
            delay_median=float(num("detection_delay").median()) if g["detected"].any() else float("nan"),
            delay_p25=float(num("detection_delay").quantile(.25)) if g["detected"].any() else float("nan"),
            delay_p75=float(num("detection_delay").quantile(.75)) if g["detected"].any() else float("nan"),
            auroc_median=float(num("auroc").median()),
            pr_auc_median=float(num("pr_auc").median()),
            pa_f1_median=float(num("pa_f1").median()),
            pak_f1_median=float(num("pak_f1").median()),
            f1_median=float(num("f1").median()),
            dominant_term_mode=g["dominant_term"].mode().iat[0] if not g["dominant_term"].isna().all() else None,
            impact_rate=float((g["n_impacts"] > 0).mean()),
        ))
    return pd.DataFrame(out).sort_values(["tactic", "technique"])


def coverage_table(rows: List[Dict]) -> pd.DataFrame:
    exercised = set(r["technique"] for r in rows)
    observed_impacts = set()
    for r in rows:
        observed_impacts |= set(x for x in r["impacts"].split(";") if x)
    out = []
    for t in TECHNIQUES.values():
        status = ("exercised" if t.id in exercised else
                  "observed" if t.scope == "impact" and t.id in observed_impacts else
                  "not run")
        out.append(dict(id=t.id, name=t.name, tactics=",".join(TACTICS[x] for x in t.tactics),
                        scope=t.scope, status=status))
    return pd.DataFrame(out)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="checkpoints/run")
    ap.add_argument("--plant", default="swat")
    ap.add_argument("--trials", type=int, default=8, help="repeats of the 10-technique isolated pass")
    ap.add_argument("--steps", type=int, default=9000, help="seconds simulated per trial")
    ap.add_argument("--warmup", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pre-margin", type=int, default=150, help="seconds of normal context before an attack")
    ap.add_argument("--post-margin", type=int, default=150, help="seconds of context after an attack ends")
    ap.add_argument("--grace", type=int, default=60, help="seconds after attack end still counted as timely")
    ap.add_argument("--w-mae", type=float, default=None, help="override; default uses the bundle's frozen scoring")
    ap.add_argument("--w-pc", type=float, default=None)
    ap.add_argument("--w-gd", type=float, default=None)
    ap.add_argument("--q", type=float, default=None)
    ap.add_argument("--source", choices=["real", "twin"], default="real",
                    help="which calibration to threshold against — see the module's honesty note")
    ap.add_argument("--skip-scenarios", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    out_dir = a.out_dir or os.path.join("reports", f"mitre_{a.plant}")
    os.makedirs(out_dir, exist_ok=True)

    run = load_run(a.run, a.device)
    bundle = run["bundles"][a.plant]
    weights = {k: v for k, v in dict(mae=a.w_mae, pc=a.w_pc, gd=a.w_gd).items()
               if v is not None}
    det = bundle.detector(run["model"], a.device, source=a.source,
                          **({"weights": weights} if weights else {}),
                          **({"q": a.q} if a.q is not None else {}))
    print(bundle.pd.summary())
    print(f"[detector] weights={det.weights} threshold(last)={det.threshold('last'):.3f} source={a.source}")

    print(f"\n=== Pass A: statistical, {a.trials} trials x 10 isolated techniques ===")
    rows = run_statistical(bundle, det, a.plant, a.trials, a.steps, a.warmup, a.seed,
                           a.pre_margin, a.post_margin, a.grace)

    if not a.skip_scenarios:
        print("\n=== Pass B: reference kill-chain scenarios ===")
        rows += run_scenarios(bundle, det, a.plant, a.steps, a.warmup, a.seed,
                              a.pre_margin, a.post_margin, a.grace, out_dir)

    if not rows:
        print("\nno results — every trial failed; check the errors above")
        return

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "technique_results.csv"), index=False)

    summary = summarize([r for r in rows if r["source"] == "isolated"])
    summary.to_csv(os.path.join(out_dir, "technique_summary.csv"), index=False)

    cov = coverage_table(rows)
    cov.to_csv(os.path.join(out_dir, "coverage_matrix.csv"), index=False)

    print(f"\n=== Per-technique summary (statistical pass, n={a.trials} trials) ===")
    with pd.option_context("display.width", 160, "display.max_columns", None):
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(f"\n[coverage] {(cov.status == 'exercised').sum()}/{(cov.scope == 'process').sum()} process "
         f"techniques exercised, {(cov.status == 'observed').sum()}/{(cov.scope == 'impact').sum()} "
         f"impact techniques observed")
    print(f"\nwrote {out_dir}/technique_results.csv, technique_summary.csv, coverage_matrix.csv"
         + ("" if a.skip_scenarios else ", navigator_*.json"))


if __name__ == "__main__":
    main()

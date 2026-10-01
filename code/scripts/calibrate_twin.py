"""
scripts/calibrate_twin.py
=========================
Add a twin-referenced calibration to an existing checkpoint — no retraining.

The detector's threshold is a percentile of the composite on clean held-out
NORMAL data.  That holdout is REAL plant data, but `run_stream.py` and the
Monitoring tab score data the TWIN generates, and the two distributions are not
the same.  Measured on the tuned configuration:

    plant   clean twin median   clean twin max   real-holdout threshold
    SWaT           +5.73            +30.45               65.09
    WADI           +2.68             +7.04               23.78

The threshold sits at 2.1x and 3.4x the twin's clean MAXIMUM, so no injected
attack can reach it — which is exactly what `run_stream.py` reports
(`alarm rate 0.0%`, `recall 0.00` on both plants).  No amount of twin fidelity
work fixes this; the reference distribution is the wrong one.

This script free-runs the calibrated twin with no attacks, scores that clean
output with the stored model and the frozen scoring configuration, and stores
the resulting `calib_twin_all` / `calib_twin_last` alongside the real ones.
Nothing already in the checkpoint is modified.

    python scripts/calibrate_twin.py --run checkpoints/run2 --plant swat --write
    python scripts/calibrate_twin.py --run checkpoints/run2 --plant wadi --write

Then the twin path selects it:

    python scripts/run_stream.py --run checkpoints/run2 --plant swat --calib twin ...

IMPORTANT for the write-up: a twin-calibrated threshold measures the SIMULATION
experiment (how well injected MITRE attacks are detected against the twin's own
normal behaviour).  Real SWaT / WADI results must keep using the real-holdout
calibration — that is `source="real"`, still the default everywhere.
"""
import argparse
import os
import pickle
import shutil
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="checkpoints/run2")
ap.add_argument("--plant", required=True)
ap.add_argument("--steps", type=int, default=20000, help="clean twin seconds to calibrate on")
ap.add_argument("--warmup", type=int, default=1800)
ap.add_argument("--stride-last", type=int, default=10)
ap.add_argument("--seed", type=int, default=12345)
ap.add_argument("--write", action="store_true", help="actually modify the checkpoint")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()

from twin.pipeline import load_run                                     # noqa: E402
from twin.validation import calibrate_on_twin                          # noqa: E402

path = os.path.join(a.run, f"{a.plant}.pkl")
run = load_run(a.run, a.device)
b = run["bundles"][a.plant]
sc = b.scoring or {}
clip = sc.get("resid_clip")
print(f"=== {a.plant} — {path} ===")
print(f"  frozen scoring: {sc or '(none — library defaults)'}")
print(f"  calibrating on {a.steps:,} clean twin seconds (warmup {a.warmup:,}, resid_clip {clip})")

v = calibrate_on_twin(run["model"], b.pd, b.twin, b.physics, run["model"].win, a.device,
                      n=a.steps, warmup=a.warmup, stride_last=a.stride_last,
                      resid_clip=clip, seed=a.seed)

# what the threshold becomes, both ways, so the change is visible before writing
det_real = b.detector(run["model"], a.device, source="real")
w = det_real.weights
for mode in ("all", "last"):
    real_c = (b.calib_all if mode == "all" else b.calib_last)
    twin_c = v["calib_all"] if mode == "all" else v["calib_last"]
    q = det_real.q
    print(f"  [{mode:4s}] threshold  real-holdout {real_c.threshold(w, 'percentile', q):>9.2f}"
          f"   twin {twin_c.threshold(w, 'percentile', q):>9.2f}")

comp = v["calib_last"].composite(v["calib_last"].holdout_terms, w)
print(f"  clean twin composite: median {np.median(comp):+.2f}  p95 {np.percentile(comp, 95):+.2f}  "
      f"max {comp.max():+.2f}")

if not a.write:
    print("\n(dry run — pass --write to store the twin calibration)")
    sys.exit(0)

with open(path, "rb") as f, warnings.catch_warnings():
    warnings.simplefilter("ignore")
    s = pickle.load(f)
shutil.copy2(path, path + ".pretwincal.bak")
s["calib_twin_all"] = v["calib_all"].to_dict()
s["calib_twin_last"] = v["calib_last"].to_dict()
s["twin_calib_meta"] = dict(steps=a.steps, warmup=a.warmup, seed=a.seed, resid_clip=clip)
with open(path, "wb") as f:
    pickle.dump(s, f)
print(f"\n[backup] {os.path.basename(path)}.pretwincal.bak")
print(f"[write]  {path}")
print(f"\nverify with:")
print(f"  python scripts/verify_twin_fixes.py --run {a.run} --plant {a.plant}")
print(f"  python scripts/run_stream.py --run {a.run} --plant {a.plant} --calib twin "
      f"--steps 6000 --attack-module mitre --attacks 6")

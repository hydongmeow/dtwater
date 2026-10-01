"""
scripts/apply_scoring.py
========================
Freeze a chosen scoring configuration into an existing checkpoint — no retraining.

`scripts/tune_score.py` picks the settings; this writes them in, and rebuilds the
calibration under the SAME per-channel clip so the stored threshold describes the
statistic actually being thresholded.  After this, `run_stream.py`, `app/ui.py`
and anything else calling `PlantBundle.detector()` pick the settings up by
default.

    python scripts/apply_scoring.py --run checkpoints/run --plant wadi \\
        --w-pc 1.0 --w-mae 0.3 --q 99.0 --dwell 5 --resid-clip 2

    python scripts/apply_scoring.py --run checkpoints/run --plant swat \\
        --w-pc 0.5 --w-mae 0.1 --q 99.0 --dwell 5 --adaptive

`--adaptive` scores against a robust trailing baseline instead of a constant.
Use it wherever the plant's normal operating point drifts between the clean
holdout period and the moment of use — on SWaT the fixed threshold gives a
0.54 % false-positive rate on the holdout and 87 % on the attack period.

Nothing is written until `--write`; without it this is a dry run that prints
what would change.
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
ap.add_argument("--run", default="checkpoints/run")
ap.add_argument("--plant", required=True)
ap.add_argument("--w-pc", type=float, default=None)
ap.add_argument("--w-mae", type=float, default=None)
ap.add_argument("--q", type=float, default=None)
ap.add_argument("--dwell", type=int, default=None)
ap.add_argument("--resid-clip", type=float, default=None, help="omit for none/off")
ap.add_argument("--adaptive", action="store_true")
ap.add_argument("--adapt-block", type=int, default=300)
ap.add_argument("--adapt-blocks", type=int, default=6)
ap.add_argument("--adapt-lag", type=int, default=1)
ap.add_argument("--adapt-freeze-z", type=float, default=3.0,
                help="scores above this do not feed the trailing baseline, so a sustained "
                     "attack cannot mask itself. Measured: recall inside a 36,000 s incident "
                     "goes from 4%% to 100%% at the same false-alarm rate.")
ap.add_argument("--write", action="store_true", help="actually modify the checkpoint")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()

path = os.path.join(a.run, f"{a.plant}.pkl")
with open(path, "rb") as f, warnings.catch_warnings():
    warnings.simplefilter("ignore")
    s = pickle.load(f)

old = s.get("scoring", {})
new = dict(
    w_pc=a.w_pc if a.w_pc is not None else old.get("w_pc", 0.1),
    w_mae=a.w_mae if a.w_mae is not None else old.get("w_mae", 0.1),
    q=a.q if a.q is not None else old.get("q", 99.5),
    dwell=a.dwell if a.dwell is not None else old.get("dwell", 1),
    resid_clip=a.resid_clip if a.resid_clip is not None else old.get("resid_clip"),
    adaptive=bool(a.adaptive or old.get("adaptive", False)),
    adapt_block=a.adapt_block, adapt_blocks=a.adapt_blocks, adapt_lag=a.adapt_lag,
    adapt_freeze_z=a.adapt_freeze_z,
)
print(f"=== {a.plant} — {path} ===")
print(f"  was : {old or '(defaults: w_pc 0.1, w_mae 0.1, q 99.5, dwell 1, no clip, fixed threshold)'}")
print(f"  now : {new}")

clip_changed = new["resid_clip"] != old.get("resid_clip")
if clip_changed:
    print(f"\n[calib] resid_clip changed to {new['resid_clip']} — rebuilding calib_all / calib_last "
          f"so the threshold describes the same statistic")

if not a.write:
    print("\n(dry run — pass --write to apply)")
    sys.exit(0)

if clip_changed:
    from twin.data import load_plant                                     # noqa: E402
    from twin.losses import PhysicsEngine, Views                         # noqa: E402
    from twin.model import load_checkpoint                               # noqa: E402
    from twin.pipeline import _scalers_from_arrays                       # noqa: E402
    from twin.simulator import DigitalTwin                               # noqa: E402
    from twin.validation import validate_holdout                         # noqa: E402
    from twin.data import PlantData                                      # noqa: E402

    model, _ = load_checkpoint(os.path.join(a.run, "model.pt"), a.device)
    # checkpoints written before the array-based scaler format store the sklearn
    # objects directly — load_run() has the same branch
    std, mm = (_scalers_from_arrays(s["scalers"]) if "scalers" in s
               else (s["std_scaler"], s["mm_scaler"]))
    pd_ = PlantData(a.plant, s["features"], s["train_head"], s["holdout"], s["test"], s["y_test"],
                    std_scaler=std, mm_scaler=mm, synthetic=s["synthetic"])
    twin = DigitalTwin(s["twin_spec"], s["features"])
    twin.stat, twin.sensor_noise = s["twin_stat"], s["twin_noise"]; twin.reset()
    phys = PhysicsEngine(a.plant, s["features"], Views(std, mm), twin=twin,
                         use_piloss=s["use_piloss"])
    phys.norm = torch.tensor(s["physics_norm"]); phys.to(a.device)
    v = validate_holdout(model, pd_, phys, model.win, a.device, resid_clip=new["resid_clip"])
    s["calib_all"], s["calib_last"] = v["calib_all"].to_dict(), v["calib_last"].to_dict()
    s["val_table"], s["val_summary"] = v["table"], v["summary"]
    print(f"[calib] rebuilt: {v['summary']}")

shutil.copy2(path, path + ".prescoring.bak")
s["scoring"] = new
with open(path, "wb") as f:
    pickle.dump(s, f)
print(f"\n[backup] {os.path.basename(path)}.prescoring.bak")
print(f"[write]  {path}")
print("\nverify with:")
print(f"  python scripts/tune_score.py --run {a.run} --plant {a.plant}")
print(f"  python scripts/run_stream.py --run {a.run} --plant {a.plant} --attack-module mitre --attacks 6")

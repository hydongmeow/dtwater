"""
scripts/run_grid.py
===================
Train and evaluate the full ablation grid: every arm × every seed, both plants.

    python scripts/run_grid.py --seeds 0 1 2 3 4 --epochs 15 --data-dir ../data

Ordering is **seed-outer, arm-inner**, so after the first pass there is already a
complete arm sweep at one seed and after the third a complete three-seed grid.
A run that is interrupted can be resumed: a (arm, seed) whose result JSON already
exists is skipped unless ``--force`` is given.

Every arm sees the same data, the same split, the same identified topology, the
same threshold rule and the same evaluation code.  The only things that vary are
the two axes the arms are defined on, so a difference between two rows can only
come from those.

Each run writes
    checkpoints/<arm>_s<seed>/       model + per-plant bundle
    reports/raw/<arm>_s<seed>.json   every metric, both plants
    reports/grid_log.jsonl           one line per completed run (timing, status)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from twin.pipeline import ARMS                                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run_one(arm: str, seed: int, a) -> dict:
    """Train then evaluate one (arm, seed) in SEPARATE processes.

    Separate rather than in-process so that a CUDA out-of-memory or a numerical
    failure in one cell cannot take the grid down with it, and so each run starts
    from a clean allocator — 25 sequential runs in one process fragment GPU
    memory badly on a 6 GB card.
    """
    tag = f"{arm}_s{seed}"
    ckpt = os.path.join(a.ckpt_dir, tag)
    out = os.path.join(a.raw_dir, f"{tag}.json")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    rec = {"arm": arm, "seed": seed, "tag": tag, "checkpoint": ckpt, "report": out}

    if os.path.exists(out) and not a.force:
        print(f"[grid] {tag}: result exists, skipping (use --force to redo)")
        rec["status"] = "skipped"
        return rec

    t0 = time.time()
    train = [sys.executable, "-u", os.path.join(HERE, "train.py"),
             "--arm", arm, "--seed", str(seed), "--out", ckpt,
             "--plants", *a.plants, "--data-dir", a.data_dir,
             "--epochs", str(a.epochs), "--patience", str(a.patience),
             "--d-model", str(a.d_model), "--d-ff", str(a.d_ff),
             "--e-layers", str(a.e_layers), "--batch", str(a.batch)]
    print(f"\n{'=' * 78}\n[grid] TRAIN {tag}  ({ARMS[arm]['label']})\n{'=' * 78}")
    p = subprocess.run(train, cwd=ROOT, env=env)
    rec["train_s"] = round(time.time() - t0, 1)
    if p.returncode != 0:
        rec["status"] = f"train failed (rc={p.returncode})"
        print(f"[grid] {tag}: TRAIN FAILED")
        return rec

    t1 = time.time()
    ev = [sys.executable, "-u", os.path.join(HERE, "evaluate.py"),
          "--run", ckpt, "--out", out, "--plants", *a.plants]
    print(f"\n[grid] EVAL {tag}")
    p = subprocess.run(ev, cwd=ROOT, env=env)
    rec["eval_s"] = round(time.time() - t1, 1)
    rec["status"] = "ok" if p.returncode == 0 else f"eval failed (rc={p.returncode})"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--plants", nargs="+", default=["swat", "wadi"])
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--d-ff", type=int, default=256)
    ap.add_argument("--e-layers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--force", action="store_true")
    # Separate trees let two configurations (say two epoch budgets) coexist.
    # Without them both would write checkpoints/<arm>_s<seed> and
    # reports/raw/<arm>_s<seed>.json, and because a cell is skipped when its
    # RESULT JSON exists, the second configuration would silently train nothing.
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--raw-dir", default="reports/raw")
    ap.add_argument("--log", default="reports/grid_log.jsonl")
    a = ap.parse_args()

    os.makedirs(os.path.join(ROOT, a.raw_dir), exist_ok=True)
    os.makedirs(os.path.join(ROOT, a.ckpt_dir), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.log)) or ".", exist_ok=True)
    log_path = os.path.join(ROOT, a.log)
    total = len(a.seeds) * len(a.arms)
    print(f"[grid] {total} run(s): arms={a.arms} seeds={a.seeds} "
          f"plants={a.plants} epochs={a.epochs} patience={a.patience} "
          f"d_model={a.d_model} ckpt={a.ckpt_dir} raw={a.raw_dir}")
    t0 = time.time()
    done = 0
    for seed in a.seeds:                      # seed-outer: a complete arm sweep first
        for arm in a.arms:
            rec = run_one(arm, seed, a)
            done += 1
            rec["elapsed_total_s"] = round(time.time() - t0, 1)
            rec["progress"] = f"{done}/{total}"
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            el = time.time() - t0
            print(f"[grid] {rec['progress']}  {rec['tag']}: {rec['status']}  "
                  f"({el / 60:.0f} min elapsed, ~{el / done * (total - done) / 60:.0f} min left)")
    print(f"[grid] done in {(time.time() - t0) / 60:.0f} min -> {log_path}")


if __name__ == "__main__":
    main()

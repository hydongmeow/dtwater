"""
scripts/train.py
================
Train one ablation arm of the shared model on one or both plants, validate on
held-out normal data and save the run.

    python scripts/train.py --arm A5_full --plants swat wadi --data-dir ../data \
        --out checkpoints/A5_full_s0 --seed 0 --epochs 10

``--arm`` selects one of the five configurations declared in ``twin.pipeline.ARMS``
and sets ``--graph`` / ``--base-graph`` / ``--loss`` accordingly; any of those can
still be overridden explicitly on the command line for a one-off experiment.

Without the CSVs under ``--data-dir`` the pipeline falls back to synthetic data
from the calibrated twin (clearly marked SYNTHETIC in the logs and the UI).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from twin.pipeline import ARMS, TrainConfig, build_all      # noqa: E402


def add_config_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """One flag per TrainConfig field, typed from its default."""
    for k, v in TrainConfig().__dict__.items():
        flag = f"--{k.replace('_', '-')}"
        if isinstance(v, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"),
                            default=None)
        else:
            ap.add_argument(flag, type=type(v), default=None)
    return ap


def config_from_args(a) -> TrainConfig:
    """Arm defaults first, then any explicitly-passed override."""
    base = TrainConfig.for_arm(a.arm) if a.arm else TrainConfig()
    for k in TrainConfig().__dict__:
        v = getattr(a, k, None)
        if v is not None:
            setattr(base, k, v)
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS), default=None,
                    help="ablation arm; sets graph / base-graph / loss")
    ap.add_argument("--plants", nargs="+", default=["swat", "wadi"])
    ap.add_argument("--data-dir", default="../data")
    ap.add_argument("--out", default=None)
    add_config_args(ap)
    a = ap.parse_args()

    cfg = config_from_args(a)
    out = a.out or f"checkpoints/{a.arm or 'run'}_s{cfg.seed}"
    if a.arm:
        print(f"[arm] {a.arm}: {ARMS[a.arm]['label']}")
    build_all(a.plants, cfg, a.data_dir, out)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()

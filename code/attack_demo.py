"""
scripts/attack_demo.py
======================
Generate a large random MITRE ATT&CK for ICS campaign and describe what it
contains — no training, no checkpoint, no dataset.

    python attack_demo.py                      # SWaT, 1000 attacks, nothing written
    python attack_demo.py --plant wadi --save

The twin is built straight from the plant spec (``make_twin``), which takes
~0.1 s, so this is a quick way to sanity-check the attack generator and to get
the campaign composition for the paper's §IV-3 description.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from twin.mitreattacks import (TACTICS, expand_targets,
                               random_mitre_campaign)
from twin.simulator import make_twin

PROCESS = {"swat": "water treatment", "wadi": "water distribution"}

# Read off what each effect class actually mutates in twin/mitreattacks.py.
#
# These only rewrite the returned observation vector.  They never touch
# twin.forced, twin.obs_override, tank/actuator attributes or the control rules,
# so the plant keeps running normally underneath and nothing survives the window.
OBSERVATION_ONLY = {"FreezeReport", "ReplayReports", "ClampAlarmBand"}
# These reach twin.forced (a held actuator command), twin.obs_override (the value
# the CONTROLLER reads), tank/actuator parameters, or the rule set — so the plant
# genuinely runs differently and the resulting levels are still wrong afterwards.
STATE_CHANGING = {"ForceCommand", "FreezeCommand", "BlockLink", "IOImage",
                  "ModifyParameter", "ModifyProgram", "ManualMode",
                  "Shutdown", "BruteForceIO", "AiTM"}


def classify(a, twin) -> str:
    """'instant' or 'propagating' — see the module docstring.

    SpoofReport is the only effect whose answer depends on ``feed_controller``:
    it writes twin.obs_override — the level the controller acts on — only when
    that flag is set AND the target is a tank.  Otherwise it deceives the
    historian alone and the process is untouched.  Every other effect ignores
    the flag entirely, which is why it cannot be used as a general test.
    """
    eff = type(a.effect).__name__
    if eff in STATE_CHANGING:
        return "propagating"
    if eff in OBSERVATION_ONLY:
        return "instant"
    if eff == "SpoofReport":
        fed = a.feed_controller and any(t in twin.tanks
                                        for t in expand_targets(a.targets, twin))
        return "propagating" if fed else "instant"
    return "propagating"                       # unknown effect: assume the worse


def generate(twin, n: int, batch: int, steps: int, seed: int):
    """``n`` attacks, built in batches so targets and parameters vary."""
    out = []
    b = 0
    while len(out) < n:
        camp = random_mitre_campaign(twin, steps, n_attacks=batch, seed=seed + b)
        out.extend(camp)
        b += 1
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", default="swat", choices=("swat", "wadi"))
    ap.add_argument("--save", action="store_true",
                    help="write the attack list to CSV (default: print only)")
    ap.add_argument("-n", "--n-attacks", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=10,
                    help="attacks per generated campaign")
    ap.add_argument("--steps", type=int, default=9000,
                    help="campaign length the attacks are spread over")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    twin = make_twin(a.plant)
    lv = [t for t in twin.tanks if t in twin.idx]
    pumps = [x for x, act in twin.acts.items()
             if act.kind == "pump" and act.flow and x in twin.idx]
    valves = [x for x, act in twin.acts.items()
              if act.kind == "valve" and act.flow and x in twin.idx]

    print(f"[attack_demo] simulation is done based on {a.plant.upper()} — "
          f"{PROCESS[a.plant]}")
    print(f"[attack_demo] plant model: {len(twin.feature_names)} tags, "
          f"{len(lv)} tank level(s), {len(pumps)} pump(s), {len(valves)} valve(s)")
    print(f"[attack_demo] generating {a.n_attacks:,} random MITRE ATT&CK for ICS "
          f"attacks ({a.batch} per campaign over {a.steps:,} steps)...")

    atks = generate(twin, a.n_attacks, a.batch, a.steps, a.seed)

    rows = []
    by_tech = defaultdict(list)
    for x in atks:
        prop = classify(x, twin)
        rows.append({"technique": x.technique, "name": x.tech.name.split(": ")[-1],
                     "tactic": TACTICS[x.tactic], "targets": ",".join(x.targets),
                     "start": x.start, "duration": x.duration,
                     "feed_controller": x.feed_controller,
                     "effect": type(x.effect).__name__, "propagation": prop})
        by_tech[x.technique].append(rows[-1])

    n = len(rows)
    print(f"\n=== generated attacks: {n:,} ===")
    hdr = f"{'technique':<12} {'name':<26} {'tactic':<22} {'effect':<16} {'n':>5} {'share':>7}  propagation"
    print(hdr)
    print("-" * len(hdr))
    for tid in sorted(by_tech, key=lambda k: -len(by_tech[k])):
        g = by_tech[tid]
        r = g[0]
        props = Counter(x["propagation"] for x in g)
        ptxt = ("propagating" if set(props) == {"propagating"}
                else "instant" if set(props) == {"instant"}
                else f"mixed ({props['propagating']} prop / {props['instant']} inst)")
        print(f"{tid:<12} {r['name'][:26]:<26} {r['tactic'][:22]:<22} "
              f"{r['effect']:<16} {len(g):>5} {len(g)/n:>6.1%}  {ptxt}")

    inst = [x for x in rows if x["propagation"] == "instant"]
    prop = [x for x in rows if x["propagation"] == "propagating"]
    print(f"\n=== effect on the process ===")
    print(f"  instant (observation only, nothing carries past the attack window) "
          f": {len(inst):>5}  ({len(inst)/n:.1%})")
    print(f"  propagating (plant state is altered, wrong on later timesteps)     "
          f": {len(prop):>5}  ({len(prop)/n:.1%})")
    print(f"  of the propagating ones, {sum(1 for x in prop if x['effect'] == 'SpoofReport')}"
          f" are report spoofs the CONTROLLER acted on")

    d = np.array([x["duration"] for x in rows])
    print(f"\n=== duration (seconds) ===")
    print(f"  min {d.min()}   median {int(np.median(d))}   max {d.max()}   "
          f"total attacked time {d.sum():,}s across {n:,} attacks")

    tac = Counter(x["tactic"] for x in rows)
    print(f"\n=== tactics ({len(tac)}) ===")
    for k, v in tac.most_common():
        print(f"  {k:<28} {v:>5}  ({v/n:.1%})")

    tgt = Counter()
    for x in rows:
        for t in x["targets"].split(","):
            tgt[t] += 1
    print(f"\n=== most targeted tags (top 10 of {len(tgt)}) ===")
    for k, v in tgt.most_common(10):
        print(f"  {k:<28} {v:>5}")

    if a.save:
        out = a.out or os.path.join("reports", "attack_demo",
                                    f"attacks_{a.plant}.csv")
        os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[attack_demo] saved {n:,} attacks -> {out}")
    else:
        print(f"\n[attack_demo] nothing written (pass --save to write the CSV)")


if __name__ == "__main__":
    main()

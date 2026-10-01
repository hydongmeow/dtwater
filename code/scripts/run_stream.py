"""
scripts/run_stream.py
=====================
Console demo of the pub/sub monitoring loop (§3.1): each stage publishes its
rolling window on the bus, the detector subscriber re-assembles and scores.

    # legacy ad-hoc attacks (attacks.py)
    python scripts/run_stream.py --run checkpoints/run --plant swat --steps 3000 --attack-module legacy
    # MITRE ATT&CK for ICS random campaign (mitreattacks.py)
    python scripts/run_stream.py --run checkpoints/run --plant swat --steps 6000 --attack-module mitre --attacks 6
    # one named MITRE reference scenario (see --list-scenarios)
    python scripts/run_stream.py --run checkpoints/run --plant swat --attack-module scenario --scenario aitm-link
    # persistent Redis Streams instead of the in-process bus
    python scripts/run_stream.py ... --redis redis://localhost:6379
"""
import argparse, asyncio, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
from twin.pipeline import load_run
from twin.stream import Bus, RedisStreamsBus, run_pipeline
from twin.detector import top_channels

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="checkpoints/run"); ap.add_argument("--plant", default="swat")
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--rate", type=float, default=200)
ap.add_argument("--attack-module", choices=["legacy", "mitre", "scenario", "none"], default="mitre")
ap.add_argument("--attacks", type=int, default=3, help="number of attacks for legacy / mitre campaigns")
ap.add_argument("--scenario", default="overflow-by-spoof", help="name from --list-scenarios")
ap.add_argument("--list-scenarios", action="store_true")
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--layer", default=None, help="write an ATT&CK Navigator layer JSON here (mitre / scenario)")
ap.add_argument("--calib", choices=["twin", "real"], default="twin",
                help="which calibration the threshold comes from. The source here IS the twin, "
                     "so 'twin' is correct: a real-holdout threshold sits 2-3x above the twin's "
                     "clean maximum and can never fire. Needs scripts/calibrate_twin.py first; "
                     "'real' reproduces the old behaviour.")
ap.add_argument("--redis", default=None)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()

run = load_run(a.run, a.device); b = run["bundles"][a.plant]
try:
    det = b.detector(run["model"], a.device, source=a.calib)
except ValueError as e:
    print(f"[calib] {e}\n[calib] falling back to the real-holdout calibration — expect almost no alarms")
    det = b.detector(run["model"], a.device, source="real")
    a.calib = "real"
print(f"[calib] threshold from the {a.calib.upper()} normal distribution "
      f"(thr={det.threshold('last'):.2f}, w_pc={det.weights['pc']}, clip={det.resid_clip}, "
      f"adaptive={det.adaptive}, dwell={det.dwell})")
tw = b.twin; tw.reset(); tw.warmup(600); t0 = tw.t          # attack times are in twin time

# ── build the attack list ─────────────────────────────────────────────────────
campaign = None                                             # MitreCampaign when available
if a.attack_module == "legacy":
    from twin.attacks import random_attack_campaign
    camp = random_attack_campaign(tw, a.steps, n_attacks=a.attacks, seed=a.seed) if a.attacks else []
elif a.attack_module == "mitre":
    from twin.mitreattacks import MitreCampaign, random_mitre_campaign
    camp = random_mitre_campaign(tw, a.steps, n_attacks=a.attacks, seed=a.seed) if a.attacks else []
    campaign = MitreCampaign(f"random-{a.plant}-{a.seed}", ["T0883", "T0859", "T0861", "T0801"], camp,
                             "random mixed-technique campaign")
elif a.attack_module == "scenario":
    from twin.mitreattacks import scenario_library
    lib = {c.name: c for c in scenario_library(tw)}
    if a.list_scenarios or a.scenario not in lib:
        print("available scenarios:")
        for c in lib.values():
            span = max(x.end for x in c.attacks) - t0
            print(f"  {c.name:24s} needs --steps >= {span + 200:5d}   {c.description}")
        sys.exit(0 if a.list_scenarios else 1)
    campaign = lib[a.scenario]
    camp = campaign.attacks
    need = max(x.end for x in camp) - t0 + 200
    if a.steps < need:
        print(f"[note] --steps raised from {a.steps} to {need} so the scenario window fits")
        a.steps = need
else:
    camp = []

for c in camp:
    if hasattr(c, "reset"):                                   # MitreAttack: clear setup/trace state
        c.reset()
    print("[attack]", c.describe())

# ── run the bus ───────────────────────────────────────────────────────────────
state = {"alarm": False, "first_alarm": {}}

def on_score(r):
    t_twin = r["t"] + t0
    for c in camp:                                            # detection delay per attack
        if c.active(t_twin) and r["alarm"] and c.name not in state["first_alarm"]:
            state["first_alarm"][c.name] = t_twin - c.start
    if r["alarm"] != state["alarm"]:
        state["alarm"] = r["alarm"]
        tag = "ALARM" if r["alarm"] else "clear"
        top = ", ".join(f"{t}:{v:+.1f}" for t, v in top_channels(r["resid"], b.pd.features, 3))
        print(f"t={t_twin:6d} {tag:5s} score={r['composite']:.2f} thr={r['threshold']:.2f} "
              f"terms={ {k: round(v, 2) for k, v in r['contrib'].items()} } top={top}")

bus = RedisStreamsBus(a.redis) if a.redis else Bus()
scores, bus = asyncio.run(run_pipeline(det, b.pd.features, a.plant, lambda: tw.step(camp),
                                       a.steps, a.rate, on_score, bus))

# ── summary ───────────────────────────────────────────────────────────────────
y = np.array([any(c.active(s["t"] + t0) for c in camp) for s in scores]); al = np.array([s["alarm"] for s in scores])
print(f"\n{len(scores)} scored steps | alarm rate {al.mean():.1%} | attack rate {y.mean():.1%} | "
      f"recall {(al & y).sum() / max(y.sum(), 1):.2f} | precision {(al & y).sum() / max(al.sum(), 1):.2f} | "
      f"bus drops {bus.dropped}")
for c in camp:
    d = state["first_alarm"].get(c.name)
    print(f"  {c.name:60s} detection delay: {'not detected' if d is None else f'{d} s'}")
if campaign is not None:
    print()
    print(campaign.report(tw))                                # kill chain + observed Impact techniques
    if a.layer:
        campaign.save_layer(a.layer, tw)
        print(f"[layer] ATT&CK Navigator layer written to {a.layer} (domain ics-attack)")

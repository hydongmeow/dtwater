"""attacks.py - attacks on the calibrated twin with eight MITRE ATT&CK for ICS techniques.  The effects are those of mitreattacks.py.

    tw = calibrated("swat")                          the twin after its warm-up; the second argument is the seed
    run = Run(tw);  run.add(own(tw, ...))            an own attack
    run = campaign("swat", 8)                        a random draw: 9,000 s, every technique once
    X = run.advance(60)                              the readings of the next 60 s; run.changes says what every attack changed so far
"""
import copy
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .detector import read_json
from .mitreattacks import TECHNIQUES, MitreAttack, random_mitre_campaign
from .simulator import Actuator, ChannelModel, Cycle, DerivedFlow, DigitalTwin, Follow, PlantSpec, Rule, Tank

STEPS, WARMUP, GRACE = 9000, 1800, 60                                          # seconds; GRACE: an attack is watched this long after its end
SHORTEST, LONGEST = 150, 400                                                   # length of an attack, seconds
DRAWN, LEFT_OUT = 10, ("T0806", "T0816")                                       # the draw holds ten techniques; these two change nothing in this twin
REPLAYED = 200                                                                 # seconds


# ── the calibrated twin ───────────────────────────────────────────────────────

PARTS = dict(tanks=Tank, actuators=Actuator, rules=Rule, cycles=Cycle, follows=Follow, derived=DerivedFlow)


def calibrated(plant, seed=0):
    """The twin with the constants fitted to normal data (frozen/<plant>/twin.json), after 1,800 s of warm-up."""
    c = read_json(plant, "twin.json")
    tw = DigitalTwin(PlantSpec(**{k: [PARTS[k](**x) for x in v] if k in PARTS else v for k, v in c["spec"].items()}), c["features"])
    tw.stat, tw.sensor_noise, tw.rng = {k: ChannelModel(**v) for k, v in c["channels"].items()}, c["noise"], np.random.default_rng(seed)
    tw.reset()
    tw.warmup(WARMUP)
    return tw


# ── the eight techniques ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class Variant:
    """One way to use a technique.  assets: kinds of assets it needs, one of each; value: the entry of params that can be chosen, with its meaning."""
    technique: str
    name: str
    does: str
    assets: tuple
    params: Callable                                                           # (tank or None, length in seconds) -> the usual values
    value: Optional[str] = None
    means: str = ""
    feeds: bool = False                                                        # can the controller read the false report as well?


def span(tank):
    return tank.H - tank.L


VARIANTS = [
    Variant("T1692.002", "lowered", "level report lowered by half a span", ("level",), lambda k, n: dict(mode="bias", bias=-0.5 * span(k)), "bias", "added to the report", True),
    Variant("T1692.002", "stuck", "level report held a little above H", ("level",), lambda k, n: dict(mode="stuck", value=k.H + 0.5 * (k.HH - k.H)), "value", "reported level", True),
    Variant("T1692.002", "falling", "level report falls by one span during the attack", ("level",), lambda k, n: dict(mode="drift", slope=-span(k) / n), "slope", "change per second", True),
    Variant("T1692.002", "replayed", "level report shows older values", ("level",), lambda k, n: dict(mode="replay", replay_len=REPLAYED), "replay_len", "seconds that are replayed", True),
    Variant("T1691.002", "blocked", "level report keeps its last value", ("level",), lambda k, n: {}),
    Variant("T0878", "replayed", "level report shows older values", ("level",), lambda k, n: dict(replay_len=REPLAYED), "replay_len", "seconds that are replayed"),
    Variant("T1692.001", "on", "pump forced on", ("pump",), lambda k, n: dict(value=1.0)),
    Variant("T1692.001", "off", "pump forced off", ("pump",), lambda k, n: dict(value=0.0)),
    Variant("T0830", "level raised, pump on", "level report raised and pump forced on", ("level", "pump"), lambda k, n: dict(mode="bias", bias=0.3 * span(k), value=1.0), "bias", "added to the report", True),
    Variant("T0836", "H raised", "set point H of the tank raised above HH", ("level",), lambda k, n: dict(param="H", value=k.HH * 1.02), "value", "new set point H"),
    Variant("T0889", "disabled", "control rule switched off", ("rule",), lambda k, n: dict(mode="disable")),
    Variant("T0889", "inverted", "control rule turned round", ("rule",), lambda k, n: dict(mode="invert")),
    Variant("T0835", "input", "controller reads a false level, the report stays true", ("level",), lambda k, n: dict(side="input", mode="bias", bias=0.4 * span(k), value=1.0), "bias", "added to what the controller reads"),
    Variant("T0835", "output", "pump forced off while its reported status is held", ("pump",), lambda k, n: dict(side="output", value=0.0)),
]


def title(technique):
    return f"{technique} {TECHNIQUES[technique].name}"


def variant(technique, name=None):
    """name: None for the first variant of the technique."""
    found = [v for v in VARIANTS if v.technique == technique and name in (None, v.name)]
    if not found:
        raise ValueError(f"there is no {technique} {name or ''}".rstrip())
    return found[0]


def assets(tw, kind):
    """The assets of a kind: levels, pumps with a flow, or devices with a control rule."""
    if kind == "level":
        return [t for t in tw.tanks if t in tw.idx]
    if kind == "pump":
        return [a for a, act in tw.acts.items() if act.kind == "pump" and act.flow and a in tw.idx]
    return list(dict.fromkeys([next(a for a in tw.rules if a in tw.idx), *(a for a in assets(tw, "pump") if a in tw.rules)]))


def own(tw, variant, targets, start, duration, value=None, feed=True):
    """An attack from second `start` of the twin on.  value: instead of the usual one; feed: the controller reads the false report."""
    if len(targets) != len(variant.assets) or any(t not in assets(tw, k) for t, k in zip(targets, variant.assets)):
        raise ValueError(f"{variant.technique} needs {' and '.join(variant.assets)}, not {', '.join(targets) or 'nothing'}")
    if not SHORTEST <= duration <= LONGEST:
        raise ValueError(f"an attack lasts {SHORTEST} to {LONGEST} s, not {duration}")
    params = variant.params(tw.tanks.get(targets[0]), duration)
    if value is not None:
        if variant.value is None:
            raise ValueError(f"{variant.technique}, {variant.name}: there is no value to choose")
        params[variant.value] = int(value) if variant.value == "replay_len" else float(value)
    if "replay_len" in params and not 1 <= params["replay_len"] <= min(len(tw.history), tw.history.maxlen):
        raise ValueError(f"only the last {len(tw.history)} s can be replayed")
    return MitreAttack(variant.technique, list(targets), int(start), int(duration), params, feed_controller=bool(feed) if variant.feeds else True)


# ── what an attack changed ────────────────────────────────────────────────────

class Change:
    """One attack, and the same seconds of the twin without it, from its start until GRACE seconds after its end.  Rows count from the start of the run."""

    def __init__(self, attack, t0):
        self.attack, self.start, self.stop, self.until = attack, attack.start - t0, attack.end - t0, attack.end - t0 + GRACE
        self.reports = self.plant = False                                      # does it change what is reported, and what is really there?
        self.other, self.without = None, []

    def follow(self, seen, true):
        """The present second with the attack, against the same second without it."""
        tw, rest = self.other
        x = tw.step(rest)
        self.without.append(x)
        self.reports |= not np.array_equal(seen, x)
        self.plant |= not np.array_equal(true, tw.history[-1])
        if len(self.without) == self.until - self.start:
            self.other = None

    @property
    def what(self):
        return "nothing" if not self.reports else "plant" if self.plant else "only reports"


class Run:
    """The twin second by second, with any number of attacks."""

    def __init__(self, tw):
        self.tw, self.t0, self.changes = tw, tw.t, []

    def add(self, a):
        """a: a MitreAttack that starts now or later."""
        if a.start < self.tw.t:
            raise ValueError(f"second {a.start - self.t0} is over")
        for b in (c.attack for c in self.changes):
            if a.technique == b.technique and set(a.targets) & set(b.targets) and a.start < b.end and b.start < a.end:
                raise ValueError(f"{a.technique} already runs on {', '.join(b.targets)} at this time")
        for c in self.changes:
            if c.other is not None:                                            # the seconds without c have the new attack as well
                c.other[1].append(copy.deepcopy(a))
        self.changes.append(Change(a, self.t0))
        return self.changes[-1]

    def advance(self, n):
        """The readings of the next n seconds."""
        X = np.empty((n, len(self.tw.feature_names)), np.float32)
        for i in range(n):
            for c in self.changes:
                if c.attack.start == self.tw.t:
                    c.other = copy.deepcopy((self.tw, [b.attack for b in self.changes if b is not c]))
            X[i] = self.tw.step([c.attack for c in self.changes])
            for c in self.changes:
                if c.other is not None:
                    c.follow(X[i], self.tw.history[-1])
        return X


def campaign(plant, seed):
    """The random draw of mitreattacks.py without the two techniques that change nothing.  Advance it by STEPS seconds."""
    run = Run(calibrated(plant, seed))
    for a in random_mitre_campaign(run.tw, STEPS, n_attacks=DRAWN, seed=seed):
        if a.technique not in LEFT_OUT:
            run.add(a)
    return run

"""
simulator.py
============
Physics-lite process model of a water plant, stepped at Δt = 1 s.

Every plant is a *spec* (tanks, pumps, valves, flows, the controller's
hysteresis rules and periodic cycles) plus a set of *statistical channels*
for every tag the physics does not model explicitly (quality, pressure,
standby pumps …).  The same engine runs SWaT and WADI.

Physics
-------
    tank      A·dL/dt = Σ Q_in − Σ Q_out          (explicit Euler, Δt = 1 s)
    valve     opening ramps to its command at 1/response_time per second;
              flow through it = rated · opening
    pump      flow = rated · state (0/1), only if the supplying tank is above LL
    flow      conservation is *built in*: every flow that enters a tank is a
              flow that left something else, so a downstream anomaly follows
              automatically from an upstream actuator flip.

Calibration (``calibrate(twin, X, features)``)
----------------------------------------------
    * tank gains k_in / k_out       least squares on ΔL = k_in·Q_in − k_out·Q_out
    * rated flows                   mean flow while the driving actuator is on
    * hysteresis set points         level quantiles at the actuator's switching
                                    instants
    * statistical channels          mean-on / mean-off / std / lag-1 AR on the
                                    stage's driving actuator (least squares)
    * actuator encoding             the two most common values (off, on)
    * sensor noise                  std of first differences on normal data
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from collections import deque
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .topology import component_type, group_tags


# ── spec dataclasses ──────────────────────────────────────────────────────────

@dataclass
class Tank:
    level: str                                  # level tag
    inflows: List[Tuple[str, str]]              # (flow_tag, gate_tag)
    outflows: List[Tuple[str, str]]             # (flow_tag, gate_tag)
    k_in: float = 0.19                          # level units per (flow unit · s)
    k_out: float = 0.19
    LL: float = 250.0; L: float = 500.0; H: float = 800.0; HH: float = 1000.0
    init: float = 650.0
    lo: float = 0.0; hi: float = 1200.0         # physical bounds


@dataclass
class Actuator:
    tag: str
    kind: str                                   # "pump" | "valve"
    flow: Optional[str] = None                  # flow tag it drives
    rated: float = 2.0
    response_time: float = 1.0                  # s (valves ramp)
    source_tank: Optional[str] = None           # pump needs this tank > LL
    standby: bool = False                       # stays off unless forced
    # ── measured duty behaviour, for actuators no rule / follow / cycle governs ──
    # A standby pump pinned at 0 forever is a CONSTANT channel; if the real plant
    # ran it at all, the model (trained on real data) sees a permanent multi-σ
    # residual on that tag and the alarm never clears.  duty = fraction of normal
    # time the tag reads "on"; mean_run = mean length of an on-run in seconds.
    # Both are fitted in calibrate(); duty <= 0 reproduces the old pinned-off
    # behaviour, duty >= 1 pins on.
    duty: float = 0.0
    mean_run: float = 0.0


@dataclass
class Rule:
    """Hysteresis: turn `actuator` ON when `on_cond` all true, OFF when any `off_cond` true.
    Conditions are (level_tag, 'below'|'above', setpoint_name)."""
    actuator: str
    on_cond: List[Tuple[str, str, str]]
    off_cond: List[Tuple[str, str, str]]


@dataclass
class Cycle:
    """Periodic routine (UF backwash, consumer demand): every `period` s for `duration` s
    set `on` actuators to 1 and `off` actuators to 0, overriding the rules."""
    name: str
    period: float
    duration: float
    on: List[str]
    off: List[str]
    phase: float = 0.0


@dataclass
class Follow:
    """actuator follows another actuator's state (dosing pumps follow P101 etc.)."""
    actuator: str
    leader: str


@dataclass
class DerivedFlow:
    """flow_tag = ratio · source_flow (RO permeate / reject split)."""
    tag: str
    source: str
    ratio: float


@dataclass
class PlantSpec:
    plant: str
    tanks: List[Tank]
    actuators: List[Actuator]
    rules: List[Rule]
    cycles: List[Cycle] = field(default_factory=list)
    follows: List[Follow] = field(default_factory=list)
    derived: List[DerivedFlow] = field(default_factory=list)
    off_value: float = 1.0                      # SWaT / WADI encode off=1, on=2
    on_value: float = 2.0
    extra_tags: List[str] = field(default_factory=list)   # statistical-only channels


# ── SWaT spec (swat_diagram.png) ──────────────────────────────────────────────

def swat_spec() -> PlantSpec:
    tanks = [
        Tank("LIT101", [("FIT101", "MV101")], [("FIT201", "P101")],
             LL=250, L=500, H=800, HH=1000, init=650, hi=1200),
        Tank("LIT301", [("FIT201", "P101")], [("FIT301", "P301")],
             LL=250, L=800, H=1000, HH=1200, init=900, hi=1300),
        Tank("LIT401", [("FIT301", "P301")], [("FIT401", "P401")],
             LL=250, L=800, H=1000, HH=1200, init=900, hi=1300),
    ]
    acts = [
        Actuator("MV101", "valve", "FIT101", rated=2.6, response_time=10),
        Actuator("P101", "pump", "FIT201", rated=2.45, source_tank="LIT101"),
        Actuator("P102", "pump", standby=True),
        Actuator("MV201", "valve", response_time=8),
        Actuator("P201", "pump", standby=True), Actuator("P202", "pump", standby=True),
        Actuator("P203", "pump"), Actuator("P204", "pump", standby=True),
        Actuator("P205", "pump"), Actuator("P206", "pump", standby=True),
        Actuator("P301", "pump", "FIT301", rated=2.2, source_tank="LIT301"),
        Actuator("P302", "pump", standby=True),
        Actuator("MV301", "valve", response_time=8), Actuator("MV302", "valve", response_time=8),
        Actuator("MV303", "valve", response_time=8), Actuator("MV304", "valve", response_time=8),
        Actuator("P401", "pump", "FIT401", rated=1.7, source_tank="LIT401"),
        Actuator("P402", "pump", standby=True), Actuator("P403", "pump"),
        Actuator("P404", "pump", standby=True), Actuator("UV401", "pump"),
        Actuator("P501", "pump", "FIT501", rated=1.7),
        Actuator("P502", "pump", standby=True),
        Actuator("MV501", "valve", response_time=8), Actuator("MV502", "valve", response_time=8),
        Actuator("MV503", "valve", response_time=8), Actuator("MV504", "valve", response_time=8),
        Actuator("P601", "pump", standby=True),
        Actuator("P602", "pump", "FIT601", rated=1.2),
        Actuator("P603", "pump", standby=True),
    ]
    rules = [
        Rule("MV101", [("LIT101", "below", "L")], [("LIT101", "above", "H")]),
        Rule("P101", [("LIT101", "above", "LL"), ("LIT301", "below", "H")],
             [("LIT301", "above", "HH"), ("LIT101", "below", "LL")]),
        Rule("P301", [("LIT301", "above", "L"), ("LIT401", "below", "H")],
             [("LIT401", "above", "HH"), ("LIT301", "below", "LL")]),
        Rule("P401", [("LIT401", "above", "L")], [("LIT401", "below", "LL")]),
    ]
    cycles = [Cycle("uf_backwash", period=1800, duration=45,
                    on=["P602", "MV301", "MV303"], off=["P301", "MV302"], phase=600)]
    follows = [Follow("MV201", "P101"), Follow("P203", "P101"), Follow("P205", "P101"),
               Follow("MV302", "P301"), Follow("MV304", "P301"),
               Follow("UV401", "P401"), Follow("P403", "P401"), Follow("P501", "P401"),
               Follow("MV501", "P501"), Follow("MV502", "P501"), Follow("MV503", "P501"),
               Follow("MV504", "P501")]
    derived = [DerivedFlow("FIT502", "FIT501", 0.70), DerivedFlow("FIT503", "FIT501", 0.40),
               DerivedFlow("FIT504", "FIT501", 0.18)]
    extra = ["AIT201", "AIT202", "AIT203", "DPIT301", "AIT401", "AIT402",
             "AIT501", "AIT502", "AIT503", "AIT504", "PIT501", "PIT502", "PIT503"]
    return PlantSpec("swat", tanks, acts, rules, cycles, follows, derived, 1.0, 2.0, extra)


# ── WADI spec (wadi_diagram.png) ──────────────────────────────────────────────

def wadi_spec() -> PlantSpec:
    consumers = [f"{i}01" for i in range(1, 7)]
    tanks = [
        Tank("1_LT_001_PV", [("1_FIT_001_PV", "1_MV_001_STATUS"), ("3_FIT_001_PV", "3_P_001_STATUS")],
             [("2_FIT_001_PV", "1_P_001_STATUS")],
             LL=20, L=35, H=70, HH=85, init=55, lo=0, hi=100, k_in=0.012, k_out=0.012),
        Tank("2_LT_001_PV", [("2_FIT_001_PV", "1_P_001_STATUS")], [("2_FIT_002_PV", "2_P_003_STATUS")],
             LL=25, L=45, H=75, HH=88, init=60, lo=0, hi=100, k_in=0.010, k_out=0.010),
        Tank("2_LT_002_PV", [("2_FIT_001_PV", "1_P_001_STATUS")], [("2_FIT_003_PV", "2_P_004_STATUS")],
             LL=25, L=45, H=75, HH=88, init=62, lo=0, hi=100, k_in=0.010, k_out=0.010),
        Tank("3_LT_001_PV", [(f"2_FQ_{c}_PV", f"2_MV_{c}_STATUS") for c in consumers],
             [("3_FIT_001_PV", "3_P_001_STATUS")],
             LL=15, L=30, H=70, HH=85, init=40, lo=0, hi=100, k_in=0.015, k_out=0.015),
    ]
    acts = [
        Actuator("1_MV_001_STATUS", "valve", "1_FIT_001_PV", rated=1.8, response_time=15),
        Actuator("1_MV_002_STATUS", "valve", response_time=15),
        Actuator("1_MV_003_STATUS", "valve", response_time=15),
        Actuator("1_MV_004_STATUS", "valve", response_time=15),
        Actuator("1_P_001_STATUS", "pump", "2_FIT_001_PV", rated=2.0, source_tank="1_LT_001_PV"),
        Actuator("1_P_002_STATUS", "pump", standby=True),
        Actuator("1_P_003_STATUS", "pump"), Actuator("1_P_004_STATUS", "pump", standby=True),
        Actuator("1_P_005_STATUS", "pump"), Actuator("1_P_006_STATUS", "pump"),
        Actuator("2_P_003_STATUS", "pump", "2_FIT_002_PV", rated=1.4, source_tank="2_LT_001_PV"),
        Actuator("2_P_004_STATUS", "pump", "2_FIT_003_PV", rated=1.4, source_tank="2_LT_002_PV"),
        Actuator("2_MV_001_STATUS", "valve", response_time=15),
        Actuator("2_MV_002_STATUS", "valve", response_time=15),
        Actuator("2_MV_003_STATUS", "valve", response_time=15),
        Actuator("3_P_001_STATUS", "pump", "3_FIT_001_PV", rated=1.6, source_tank="3_LT_001_PV"),
        Actuator("3_P_002_STATUS", "pump", standby=True),
        Actuator("3_P_003_STATUS", "pump", standby=True),
        Actuator("3_P_004_STATUS", "pump", standby=True),
    ] + [Actuator(f"2_MV_{c}_STATUS", "valve", f"2_FQ_{c}_PV", rated=0.45, response_time=6)
         for c in consumers]
    rules = [
        Rule("1_MV_001_STATUS", [("1_LT_001_PV", "below", "L")], [("1_LT_001_PV", "above", "H")]),
        Rule("1_P_001_STATUS", [("1_LT_001_PV", "above", "LL"), ("2_LT_001_PV", "below", "H")],
             [("2_LT_001_PV", "above", "HH"), ("1_LT_001_PV", "below", "LL")]),
        Rule("3_P_001_STATUS", [("3_LT_001_PV", "above", "H")], [("3_LT_001_PV", "below", "L")]),
    ]
    cycles = []
    for i, c in enumerate(consumers):                    # staggered consumer demand
        # NOTE: the booster pumps used to be listed here, so ANY open consumer window
        # forced them on. With realistic valve duties (~50 % each, measured) the union
        # of six windows is true 98 % of the time, while the real 2_P_003_STATUS duty
        # is 19.1 %. They are not slaved to valve position — they are duty-cycled
        # plant, so they are left to the measured-duty path in _step_duty().
        cycles.append(Cycle(f"consumer_{c}", period=2400, duration=600,
                            on=[f"2_MV_{c}_STATUS"], off=[], phase=i * 400))
    follows = [Follow("1_MV_002_STATUS", "1_P_001_STATUS"), Follow("1_P_003_STATUS", "1_P_001_STATUS"),
               Follow("1_P_005_STATUS", "1_P_001_STATUS"), Follow("1_P_006_STATUS", "1_P_001_STATUS"),
               Follow("2_MV_001_STATUS", "1_P_001_STATUS"), Follow("2_MV_002_STATUS", "1_P_001_STATUS"),
               Follow("2_MV_003_STATUS", "2_P_003_STATUS"),
               Follow("1_MV_003_STATUS", "3_P_001_STATUS"), Follow("1_MV_004_STATUS", "3_P_001_STATUS")]
    extra = ["1_AIT_001_PV", "1_AIT_002_PV", "1_AIT_003_PV", "1_AIT_004_PV", "1_AIT_005_PV",
             "2_DPIT_001_PV", "2_PIT_001_PV", "2_PIT_002_PV", "2_PIT_003_PV", "2_PIC_003_PV",
             "2_FIC_501_PV", "2A_AIT_001_PV", "2A_AIT_002_PV", "2B_AIT_001_PV", "2B_AIT_002_PV",
             "3_AIT_001_PV", "3_AIT_002_PV", "3_AIT_003_PV", "3_AIT_004_PV", "3_AIT_005_PV",
             "PLANT_START_STOP_LOG"]
    return PlantSpec("wadi", tanks, acts, rules, cycles, follows, derived=[], off_value=1.0,
                     on_value=2.0, extra_tags=extra)


SPECS = {"swat": swat_spec, "wadi": wadi_spec}


# ── statistical channel ───────────────────────────────────────────────────────

@dataclass
class ChannelModel:
    mean_off: float
    mean_on: float
    std: float
    ar: float = 0.9
    driver: Optional[str] = None
    discrete: bool = False
    values: Tuple[float, ...] = ()
    # first-order Markov chain over `values`, row-stochastic, fitted on the real
    # column.  Reproduces both the marginal (how often each level is seen) and the
    # mean dwell time (how long it stays).  A column that never moved on normal
    # data gets the identity, i.e. it stays put — which is the correct behaviour.
    trans: Optional[Tuple[Tuple[float, ...], ...]] = None
    # observed range on real normal data. A sensor cannot read outside its own
    # calibrated span, and without this the AR(1) walk drove AIT401 to 15876x the
    # real spread with p_out 100 % — values the plant never produced.
    lo: Optional[float] = None
    hi: Optional[float] = None


# ── the twin ──────────────────────────────────────────────────────────────────

class DigitalTwin:
    """Discrete-time (Δt = 1 s) plant simulator. Call step() or run(n)."""

    def __init__(self, spec: PlantSpec, feature_names: Optional[List[str]] = None,
                 seed: int = 0, dt: float = 1.0):
        self.spec = spec
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        self.tanks: Dict[str, Tank] = {t.level: t for t in spec.tanks}
        self.acts: Dict[str, Actuator] = {a.tag: a for a in spec.actuators}
        self.rules = {r.actuator: r for r in spec.rules}
        self.follows = {f.actuator: f.leader for f in spec.follows}
        phys = set(self.tanks) | set(self.acts) | {a.flow for a in spec.actuators if a.flow} \
            | {d.tag for d in spec.derived}
        if feature_names is None:
            feature_names = sorted(phys | set(spec.extra_tags))
        self.feature_names = list(feature_names)
        self.idx = {t: i for i, t in enumerate(self.feature_names)}
        self.stat: Dict[str, ChannelModel] = {}
        for t in self.feature_names:
            if t not in phys:
                self.stat[t] = self._default_channel(t)
        self.sensor_noise: Dict[str, float] = {}
        self.reset()

    # ── state ────────────────────────────────────────────────────────────────
    def reset(self):
        self.t = 0
        self._ungov = None                                    # cache, rebuilt on demand
        self.level = {k: tk.init for k, tk in self.tanks.items()}
        self.cmd = {a: 0.0 for a in self.acts}                # controller command 0/1
        self.state = {a: 0.0 for a in self.acts}              # physical opening 0..1
        self.forced: Dict[str, Tuple[float, int]] = {}        # tag → (value, until_t)
        self.flow = {a.flow: 0.0 for a in self.acts.values() if a.flow}
        self.flow.update({d.tag: 0.0 for d in self.spec.derived})
        self.stat_val = {t: m.mean_off for t, m in self.stat.items()}
        self.obs_override: Dict[str, float] = {}              # spoofed sensor readings
        self.last_obs: Optional[np.ndarray] = None
        self.history: deque = deque(maxlen=3600)              # clean observations (for replay attacks)

    def _default_channel(self, tag: str) -> ChannelModel:
        ct = component_type(tag)
        base = {"quality": 200.0, "pressure": 20.0, "flow": 0.5}.get(ct, 1.0)
        return ChannelModel(base, base * (1.5 if ct == "pressure" else 1.0),
                            std=base * 0.01, ar=0.95, driver=self._stage_driver(tag))

    def _stage_driver(self, tag: str) -> Optional[str]:
        """the flow-driving actuator of the tag's stage (for conditional channels)."""
        grp = group_tags(list(self.acts.keys()), self.spec.plant)
        for st, tags in group_tags([tag], self.spec.plant).items():
            if tag in tags:
                for a in grp.get(st, []):
                    if self.acts[a].flow:
                        return a
        return None

    # ── controller ───────────────────────────────────────────────────────────
    def _read(self, tag: str) -> float:
        """what the controller sees (spoofed if a sensor attack feeds the controller)."""
        if tag in self.obs_override:
            return self.obs_override[tag]
        return self.level.get(tag, 0.0)

    def _cond(self, c) -> bool:
        tag, rel, sp = c
        tank = self.tanks[tag]
        v, s = self._read(tag), getattr(tank, sp)
        return v < s if rel == "below" else v > s

    def _cycle_state(self):
        """(force_on, force_off, all_cycle_tags) for this tick.

        Pure function of `self.t`, so it can be asked before the command pass —
        the WADI boosters need to know which consumer windows are open, and
        reading that back out of `self.cmd` was how a stale command leaked in.
        """
        on, off, tags = set(), set(), set()
        for cyc in self.spec.cycles:
            active = ((self.t + cyc.phase) % cyc.period) < cyc.duration
            tags |= {a for a in cyc.on if a in self.cmd}
            if active:
                on |= {a for a in cyc.on if a in self.cmd}
                off |= {a for a in cyc.off if a in self.cmd}
        return on, off, tags

    def _controller(self):
        # 1. hysteresis rules — stateful by design, so these persist between ticks
        for a, r in self.rules.items():
            if any(self._cond(c) for c in r.off_cond):
                self.cmd[a] = 0.0
            elif all(self._cond(c) for c in r.on_cond):
                self.cmd[a] = 1.0

        cyc_on, cyc_off, cyc_tags = self._cycle_state()

        # 2. (the WADI "demand = any consumer valve open" heuristic used to sit here.
        #    It made the boosters permanently on — see the note in wadi_spec(). They
        #    are ungoverned now and follow their measured duty instead.)

        # 3. followers, then anything no rule / follow / cycle governs
        for a, leader in self.follows.items():
            if a in self.cmd and leader in self.cmd:
                self.cmd[a] = self.cmd[leader]
        for a in self.ungoverned():
            self.cmd[a] = self._step_duty(a)

        # 4. cycles LAST, as an override that is RELEASED when its window closes.
        #    The old code only released cycles whose name began with "consumer", so
        #    uf_backwash latched P602 / MV301 / MV303 at 1.0 for the rest of the run
        #    (measured on-fraction 1.000 against an expected 2.5 %). A tag a cycle
        #    drives, with no window open and nothing else governing it, goes off.
        for a in cyc_tags - cyc_on:
            if a not in self.rules and a not in self.follows:
                self.cmd[a] = 0.0
        for a in cyc_on:
            self.cmd[a] = 1.0
        for a in cyc_off:                       # an active cycle's interlock wins
            self.cmd[a] = 0.0

        # 5. attacker command injection overrides everything
        for a, (v, until) in list(self.forced.items()):
            if self.t < until:
                self.cmd[a] = v
            else:
                del self.forced[a]

    def ungoverned(self) -> List[str]:
        """Actuators no rule, follow, cycle or plant-specific override drives.

        ``reset()`` leaves every command at 0 and ``_controller`` only writes the
        ones it knows about, so these tags used to be CONSTANT for the whole run —
        11 of them on SWaT (P102, P201/202/204/206, P302, P402, P404, P502, P601,
        P603).  Any one of them that the real plant did run is a permanent
        residual on that channel.  They are driven from measured duty instead.
        """
        if getattr(self, "_ungov", None) is not None:
            return self._ungov
        governed = set(self.rules) | set(self.follows)
        for cyc in self.spec.cycles:
            governed |= set(cyc.on) | set(cyc.off)
        self._ungov = [a for a in self.acts if a not in governed]
        return self._ungov

    def _step_duty(self, a: str) -> float:
        """Two-state Markov chain matched to the tag's measured duty and run length.

        p(on→off) = 1/mean_run and p(off→on) = p(on→off)·duty/(1−duty) give a
        stationary on-fraction of exactly `duty` and a mean on-run of exactly
        `mean_run`, so the twin reproduces both numbers the real column shows.
        duty <= 0 → pinned off (old behaviour); duty >= 1 → pinned on.
        """
        act = self.acts[a]
        duty = float(getattr(act, "duty", 0.0) or 0.0)
        if duty <= 1e-6:
            return 0.0
        if duty >= 1.0 - 1e-6:
            return 1.0
        p_off = 1.0 / max(float(getattr(act, "mean_run", 0.0) or 0.0), 1.0)
        p_on = min(p_off * duty / (1.0 - duty), 1.0)
        if self.cmd.get(a, 0.0) > 0.5:
            return 0.0 if self.rng.random() < p_off else 1.0
        return 1.0 if self.rng.random() < p_on else 0.0

    # ── physics ──────────────────────────────────────────────────────────────
    def _actuators(self):
        for a, act in self.acts.items():
            target = self.cmd[a]
            if act.kind == "pump":
                self.state[a] = target
            else:
                step = self.dt / max(act.response_time, 1e-6)
                self.state[a] += np.clip(target - self.state[a], -step, step)
        for a, act in self.acts.items():
            if act.flow:
                q = act.rated * self.state[a]
                if act.source_tank and self.level[act.source_tank] <= self.tanks[act.source_tank].lo + 1e-6:
                    q = 0.0                                          # nothing to pump
                self.flow[act.flow] = max(q, 0.0)
        for d in self.spec.derived:
            self.flow[d.tag] = d.ratio * self.flow.get(d.source, 0.0)

    def _tanks(self):
        for k, tk in self.tanks.items():
            q_in = sum(self.flow.get(f, 0.0) for f, _ in tk.inflows)
            q_out = sum(self.flow.get(f, 0.0) for f, _ in tk.outflows)
            self.level[k] = float(np.clip(self.level[k] + (tk.k_in * q_in - tk.k_out * q_out) * self.dt,
                                          tk.lo, tk.hi))

    def _statistical(self):
        for tag, m in self.stat.items():
            if m.discrete:
                self.stat_val[tag] = self._step_discrete(tag, m)
                continue
            on = self.state.get(m.driver, 0.0) if m.driver else 0.0
            target = m.mean_off + (m.mean_on - m.mean_off) * on
            v = self.stat_val[tag]
            nxt = m.ar * v + (1 - m.ar) * target + self.rng.normal(0, m.std * np.sqrt(1 - m.ar ** 2))
            lo, hi = getattr(m, "lo", None), getattr(m, "hi", None)
            if lo is not None and hi is not None:
                nxt = min(max(nxt, lo), hi)          # a sensor cannot leave its span
            self.stat_val[tag] = nxt

    def _step_discrete(self, tag: str, m: ChannelModel) -> float:
        """One step of a low-cardinality (status / switch / alarm-bit) channel.

        The old rule was ``with p=5e-4 jump to a uniformly random level and stay
        there``: it ignored the real marginal (a bit that is 99.9 % low was sent
        high half the time) and it *latched* — nothing ever brought it back.  Over
        a 5 000 s run that is ~2.5 expected flips per channel, so most switch tags
        ended the run stuck at a level the model has essentially never seen, which
        is where the permanent alarm came from.  A fitted first-order chain has the
        right marginal and the right dwell time, and returns to the mode by itself.
        """
        v = float(self.stat_val[tag])
        vals = m.values
        if len(vals) < 2:
            return v
        T = getattr(m, "trans", None)
        if T is None:                                     # checkpoint written before trans existed
            if self.rng.random() < 0.0005:
                v = float(self.rng.choice(vals))
            return v
        i = int(np.argmin([abs(v - u) for u in vals]))
        row = np.asarray(T[i], dtype=float)
        s = row.sum()
        if not np.isfinite(s) or s <= 0:
            return v
        return float(vals[int(self.rng.choice(len(vals), p=row / s))])

    # ── observation ──────────────────────────────────────────────────────────
    def true_state(self) -> Dict[str, float]:
        s = {}
        s.update(self.level)
        s.update(self.flow)
        s.update(self.stat_val)
        for a in self.acts:
            s[a] = self.spec.off_value + (self.spec.on_value - self.spec.off_value) * (1.0 if self.state[a] > 0.5 else 0.0)
        return s

    def observe(self) -> np.ndarray:
        s = self.true_state()
        obs = np.zeros(len(self.feature_names), dtype=np.float32)
        for tag, i in self.idx.items():
            v = s.get(tag, 0.0)
            if tag not in self.acts:
                v += self.rng.normal(0, self.sensor_noise.get(tag, 0.0))
            obs[i] = v
        return obs

    def step(self, attacks: Optional[Sequence] = None) -> np.ndarray:
        """One second of plant time. Returns the observation vector (attacked if any)."""
        self._controller()
        self._actuators()
        self._tanks()
        self._statistical()
        obs = self.observe()
        self.history.append(obs.copy())                       # truth, before any attack
        self.obs_override = {}
        if attacks:
            for atk in attacks:
                hook = getattr(atk, "on_step", None)          # MITRE attacks: setup / tick / teardown
                if hook is not None:
                    obs = hook(self, obs)
                if atk.active(self.t):
                    obs = atk.apply(self, obs)
        self.last_obs = obs
        self.t += 1
        return obs

    def warmup(self, n: int = 600):
        for _ in range(n):
            self.step()

    def run(self, n: int, attacks: Optional[Sequence] = None, return_labels=False):
        X = np.zeros((n, len(self.feature_names)), dtype=np.float32)
        y = np.zeros(n, dtype=np.int8)
        for i in range(n):
            X[i] = self.step(attacks)
            if attacks and any(a.active(self.t - 1) for a in attacks):
                y[i] = 1
        return (X, y) if return_labels else X


# ── calibration ───────────────────────────────────────────────────────────────

def _on_mask(col: np.ndarray, spec: PlantSpec) -> np.ndarray:
    vals, counts = np.unique(np.round(col, 3), return_counts=True)
    if len(vals) == 1:
        return col > spec.off_value
    top = vals[np.argsort(-counts)[:2]]
    return col >= max(top)


def transition_matrix(col: np.ndarray, values: Sequence[float],
                      valid: Optional[np.ndarray] = None) -> np.ndarray:
    """Row-stochastic first-order chain over `values`, fitted by counting.

    A row with no observed transitions (a level seen only as the last sample, or
    never at all) becomes 'stay put' rather than uniform, so an unseen level can
    never be entered *and* never traps the chain if it somehow is.
    """
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return np.zeros((0, 0))
    idx = np.abs(np.asarray(col, dtype=float)[:, None] - v[None, :]).argmin(1)
    T = np.zeros((n, n), dtype=float)
    if len(idx) > 1:
        a, b = idx[:-1], idx[1:]
        if valid is not None:                     # drop pairs that straddle a recording gap
            a, b = a[valid], b[valid]
        np.add.at(T, (a, b), 1.0)
    row = T.sum(1)
    for i in range(n):
        if row[i] > 0:
            T[i] /= row[i]
        else:
            T[i] = 0.0
            T[i, i] = 1.0
    return T


def _duty_and_run(on: np.ndarray) -> Tuple[float, float]:
    """(fraction of time on, mean length of an on-run in samples)."""
    on = np.asarray(on).astype(bool)
    duty = float(on.mean()) if on.size else 0.0
    if duty <= 0.0 or duty >= 1.0:
        return duty, float(on.size)
    d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    runs = ends - starts
    return duty, float(runs.mean()) if len(runs) else 1.0


def calibrate(twin: DigitalTwin, X: np.ndarray, features: List[str], verbose=True,
              seg: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Least-squares calibration of the twin against real normal data (raw units).

    seg (n,) contiguous-run ids: every step-to-step quantity (level changes,
    switching instants, sensor noise, transition counts, AR coefficients) uses
    only pairs of rows inside one run.  seg=None keeps the legacy behaviour.
    """
    spec, F = twin.spec, {t: i for i, t in enumerate(features)}
    same = (np.ones(max(len(X) - 1, 0), dtype=bool) if seg is None
            else np.asarray(seg)[1:] == np.asarray(seg)[:-1])
    fitted: Dict[str, float] = {}
    # actuator encoding
    for a in twin.acts:
        if a in F:
            vals, counts = np.unique(np.round(X[:, F[a]], 3), return_counts=True)
            top = sorted(vals[np.argsort(-counts)[:2]])
            if len(top) == 2:
                spec.off_value, spec.on_value = float(top[0]), float(top[1])
                break
    # duty / standby pairs: the spec guesses which pump of a pair runs (P401 duty, P402 standby);
    # real plants often run the other one. Swap roles when the data says so.
    swapped = _swap_duty_standby(twin, X, F)
    if swapped:
        fitted["duty_swaps"] = len(swapped)
        if verbose:
            print(f"[calibrate] duty/standby swapped from data: {swapped}")
    # rated flows: mean flow while driver on
    for a, act in twin.acts.items():
        if act.flow and a in F and act.flow in F:
            on = _on_mask(X[:, F[a]], spec)
            if on.sum() > 10:
                act.rated = float(np.mean(X[on, F[act.flow]]))
                fitted[f"rated[{act.flow}]"] = act.rated
    # measured duty for every actuator: what the ungoverned ones (standby pumps and
    # anything no rule / follow / cycle drives) are stepped from, instead of being
    # pinned off for the whole run.
    for a, act in twin.acts.items():
        if a in F:
            act.duty, act.mean_run = _duty_and_run(_on_mask(X[:, F[a]], spec))
        elif act.flow and act.flow in F:
            # the STATUS column was dropped as constant, but the flow it drives is
            # observable — infer the duty from the flow instead of pinning it off.
            # 2_P_004_STATUS is dropped on WADI, which left 2_LT_002_PV with an
            # inflow and no modelled outflow, so the tank pinned (dz -3.25, p_out 100 %).
            q = X[:, F[act.flow]].astype(np.float64)
            thr = 0.5 * float(np.mean(q[q > 0])) if np.any(q > 0) else 0.0
            if thr > 0:
                act.duty, act.mean_run = _duty_and_run(q > thr)
                act.rated = float(np.mean(q[q > thr])) if np.any(q > thr) else act.rated
                fitted[f"duty_from_flow[{a}]"] = act.duty
                if verbose:
                    print(f"[calibrate] {a}: status column absent — duty {act.duty:.1%} / "
                          f"rated {act.rated:.3f} inferred from {act.flow}")
    # cycle durations from the measured duty of the tag each cycle drives.
    # The hardcoded WADI numbers gave 6 consumer cycles x 600 s staggered 400 s in a
    # 2400 s period = union coverage 1.5, so at least one consumer valve was ALWAYS
    # open, "demand" was permanently true and 2_P_003/004_STATUS never turned off —
    # about 45 % of WADI's twin error sat on those two and everything downstream.
    # A cycle that drives a tag for `duration` of every `period` gives that tag a
    # duty of duration/period, so invert it.
    for cyc in twin.spec.cycles:
        rep = next((a for a in cyc.on
                    if a in F and a in twin.acts
                    and a not in twin.rules and a not in twin.follows
                    and 0.0 < twin.acts[a].duty < 1.0), None)
        if rep is None:
            continue
        d = float(np.clip(twin.acts[rep].duty * cyc.period, 1.0, cyc.period))
        if abs(d - cyc.duration) > 0.5:
            fitted[f"duration[{cyc.name}]"] = d
            if verbose:
                print(f"[calibrate] cycle {cyc.name}: duration {cyc.duration:.0f}s -> {d:.0f}s "
                      f"(from {rep} duty {twin.acts[rep].duty:.1%} of a {cyc.period:.0f}s period)")
        cyc.duration = d
    _cov = {}
    for cyc in twin.spec.cycles:
        _cov[cyc.period] = _cov.get(cyc.period, 0.0) + cyc.duration
    for per, tot in _cov.items():
        if tot > per:
            if verbose:
                print(f"[calibrate] WARNING cycles of period {per:.0f}s still total {tot:.0f}s "
                      f"(coverage {tot / per:.2f}x) — an always-on override may remain")
            fitted["cycle_overcoverage"] = tot / per

    ungov = [a for a in twin.ungoverned() if twin.acts[a].duty > 1e-6]
    if ungov:
        fitted["ungoverned_duty_cycled"] = len(ungov)
        if verbose:
            print("[calibrate] duty-cycled (no rule governs them): "
                  + ", ".join(f"{a} {twin.acts[a].duty:.0%}/{twin.acts[a].mean_run:.0f}s" for a in ungov[:8])
                  + (" …" if len(ungov) > 8 else ""))
    # tank gains + set points
    for k, tk in twin.tanks.items():
        if k not in F:
            continue
        L = X[:, F[k]].astype(np.float64)
        dL = np.diff(L)
        q_in = sum(X[:-1, F[f]] for f, _ in tk.inflows if f in F) if any(f in F for f, _ in tk.inflows) else None
        q_out = sum(X[:-1, F[f]] for f, _ in tk.outflows if f in F) if any(f in F for f, _ in tk.outflows) else None
        cols = [c for c in (q_in, -q_out if q_out is not None else None) if c is not None]
        if cols:
            A = np.column_stack(cols).astype(np.float64)
            keep = (np.abs(dL) < np.percentile(np.abs(dL[same]), 99.5)) & same  # spikes, gaps
            coef, *_ = np.linalg.lstsq(A[keep], dL[keep], rcond=None)
            if q_in is not None:
                tk.k_in = float(max(coef[0], 1e-4)); fitted[f"k_in[{k}]"] = tk.k_in
            if q_out is not None:
                tk.k_out = float(max(coef[-1], 1e-4)); fitted[f"k_out[{k}]"] = tk.k_out
        tk.lo, tk.hi = float(L.min() - 0.1 * np.ptp(L)), float(L.max() + 0.1 * np.ptp(L))
        tk.init = float(np.median(L))
        # set points from switching instants of the gating actuator
        gate = next((g for _, g in tk.inflows if g in F), None)
        if gate is not None:
            on = _on_mask(X[:, F[gate]], spec).astype(int)
            sw = np.diff(on) * same
            opens, closes = L[1:][sw == 1], L[1:][sw == -1]
            if len(opens) > 2 and len(closes) > 2:
                tk.L, tk.H = float(np.median(opens)), float(np.median(closes))
                # LL / HH are the pump INTERLOCKS.  Pinning them to the observed min /
                # max made them unreachable, so the only live control was the inflow
                # valve: the downstream tank could then ride its physical bound for the
                # whole run and every level sat outside [L, H] — the "already outside
                # its band (inherited)" note in the campaign report.  Keep them a fixed
                # fraction of the band outside the set points, never beyond the data.
                band = max(tk.H - tk.L, 1e-6)
                q_lo, q_hi = float(np.quantile(L, 0.001)), float(np.quantile(L, 0.999))
                tk.LL = float(max(q_lo, tk.L - 0.5 * band))
                tk.HH = float(min(q_hi, tk.H + 0.5 * band))
                if tk.LL >= tk.L:
                    tk.LL = tk.L - 0.25 * band
                if tk.HH <= tk.H:
                    tk.HH = tk.H + 0.25 * band
                tk.init = float(np.clip(np.median(L), tk.L, tk.H))
                fitted[f"L[{k}]"], fitted[f"H[{k}]"] = tk.L, tk.H
            else:
                # Too few switching instants to read the set points off the gate —
                # MV101 is on 99.4 % of the time in SWaT, so it almost never toggles.
                # The spec defaults then sit outside the level's real operating range
                # and the controller drives the tank somewhere the plant never goes
                # (LIT101: spread 0.20, p_out 100 %). Take the band from the level's
                # own distribution instead.
                tk.L, tk.H = float(np.quantile(L, 0.20)), float(np.quantile(L, 0.80))
                band = max(tk.H - tk.L, 1e-6)
                tk.LL = float(max(np.quantile(L, 0.001), tk.L - 0.5 * band))
                tk.HH = float(min(np.quantile(L, 0.999), tk.H + 0.5 * band))
                if tk.LL >= tk.L:
                    tk.LL = tk.L - 0.25 * band
                if tk.HH <= tk.H:
                    tk.HH = tk.H + 0.25 * band
                tk.init = float(np.clip(np.median(L), tk.L, tk.H))
                fitted[f"L[{k}]*"], fitted[f"H[{k}]*"] = tk.L, tk.H
                if verbose:
                    print(f"[calibrate] {k}: too few gate switches to fit the band — "
                          f"using level quantiles L={tk.L:.1f} H={tk.H:.1f}")
        # physical limits must lie outside the interlock band, otherwise the twin pins at a
        # data-derived ceiling the controller can never see as "HH" and stays there for good
        band = max(tk.HH - tk.LL, 1e-6)
        tk.hi = max(tk.hi, tk.HH + 0.15 * band)
        tk.lo = max(min(tk.lo, tk.LL - 0.15 * band), 0.0)
    # statistical channels (LS on driver on/off) and noise
    for tag, m in twin.stat.items():
        if tag not in F:
            continue
        col = X[:, F[tag]].astype(np.float64)
        uniq = np.unique(np.round(col, 4))
        if len(uniq) <= 4:
            # status / switch / alarm bit: fit the chain, not a random uniform jump.
            m.discrete, m.values = True, tuple(float(u) for u in uniq)
            T = transition_matrix(col, m.values, valid=same)
            m.trans = tuple(tuple(float(x) for x in r) for r in T)
            vals, counts = np.unique(np.round(col, 4), return_counts=True)
            mode = float(vals[int(np.argmax(counts))])       # start where the plant usually sits
            m.mean_off = m.mean_on = mode; m.std = 0.0
            continue
        if m.driver and m.driver in F:
            on = _on_mask(X[:, F[m.driver]], spec)
            if 10 < on.sum() < len(on) - 10:
                m.mean_off, m.mean_on = float(col[~on].mean()), float(col[on].mean())
            else:
                m.mean_off = m.mean_on = float(col.mean())
        else:
            m.mean_off = m.mean_on = float(col.mean())
        resid = col - np.where(_on_mask(X[:, F[m.driver]], spec), m.mean_on, m.mean_off) \
            if (m.driver and m.driver in F) else col - col.mean()
        # robust scale: resid.std() is inflated by regime shifts across the training
        # period, which is how AIT402 / AIT502 ended up ~12x the holdout spread.
        # 1.4826*MAD measures the WITHIN-regime spread and equals std for Gaussian data.
        _mad = float(np.median(np.abs(resid - np.median(resid))))
        m.std = float(min(resid.std(), 1.4826 * _mad) + 1e-9) if _mad > 0 else float(resid.std() + 1e-9)
        m.lo, m.hi = float(np.quantile(col, 0.001)), float(np.quantile(col, 0.999))
        if len(resid) > 10 and resid.std() > 0:
            r1 = np.corrcoef(resid[:-1][same], resid[1:][same])[0, 1]
            m.ar = float(np.clip(r1 if np.isfinite(r1) else 0.9, 0.0, 0.995))
    for tag in features:
        if tag in twin.tanks or tag in twin.flow:
            d = np.diff(X[:, F[tag]])[same]
            twin.sensor_noise[tag] = float(np.std(d) / np.sqrt(2) * 0.5)
    twin.feature_names = list(features)
    twin.idx = {t: i for i, t in enumerate(features)}
    for t in features:
        if t not in twin.stat and t not in twin.tanks and t not in twin.acts and t not in twin.flow:
            twin.stat[t] = twin._default_channel(t)
            twin.stat_val[t] = twin.stat[t].mean_off
    twin.reset()
    if verbose:
        print(f"[calibrate] {len(fitted)} physical parameters fitted, "
              f"{len(twin.stat)} statistical channels, encoding off={spec.off_value} on={spec.on_value}")
    return fitted


def _pair_key(tag: str) -> Optional[str]:
    """P401/P402 → 'P40'; 1_P_001_STATUS/1_P_002_STATUS → '1_P_00'; None if not a pump tag."""
    if component_type(tag) != "pump":
        return None
    m = re.match(r"^(P\d\d)\d$", tag) or re.match(r"^(\d_P_\d\d)\d", tag)
    return m.group(1) if m else None


def _rename_actuators(twin: DigitalTwin, mapping: Dict[str, str]):
    """swap tag names inside the spec so every rule / follow / cycle / tank gate follows the rename."""
    spec = twin.spec
    r = lambda t: mapping.get(t, t)
    for a in spec.actuators:
        a.tag = r(a.tag)
    for tk in spec.tanks:
        tk.inflows = [(f, r(g)) for f, g in tk.inflows]
        tk.outflows = [(f, r(g)) for f, g in tk.outflows]
    for ru in spec.rules:
        ru.actuator = r(ru.actuator)
    for fo in spec.follows:
        fo.actuator, fo.leader = r(fo.actuator), r(fo.leader)
    for cy in spec.cycles:
        cy.on, cy.off = [r(t) for t in cy.on], [r(t) for t in cy.off]
    twin.acts = {a.tag: a for a in spec.actuators}
    twin.rules = {ru.actuator: ru for ru in spec.rules}
    twin.follows = {fo.actuator: fo.leader for fo in spec.follows}
    twin._ungov = None                                  # the governed set moved with the names
    for m in twin.stat.values():
        if m.driver in mapping:
            m.driver = mapping[m.driver]


def _swap_duty_standby(twin: DigitalTwin, X: np.ndarray, F: Dict[str, int]) -> List[str]:
    pairs: Dict[str, List[str]] = {}
    for a in twin.acts:
        k = _pair_key(a)
        if k and a in F:
            pairs.setdefault(k, []).append(a)
    mapping: Dict[str, str] = {}
    for k, tags in pairs.items():
        active = [t for t in tags if not twin.acts[t].standby]
        standby = [t for t in tags if twin.acts[t].standby]
        if not active or not standby:
            continue
        duty = {t: float(_on_mask(X[:, F[t]], twin.spec).mean()) for t in tags}
        best = max(tags, key=duty.get)
        if best in standby and duty[best] > duty[active[0]] + 0.05:
            mapping[active[0]], mapping[best] = best, active[0]      # exchange names → roles swap
    if mapping:
        _rename_actuators(twin, mapping)
    return [f"{a}<->{b}" for a, b in mapping.items() if a < b]


def make_twin(plant: str, feature_names: Optional[List[str]] = None, seed: int = 0) -> DigitalTwin:
    tw = DigitalTwin(SPECS[plant.lower()](), feature_names, seed=seed)
    # default sensor noise so uncalibrated synthetic data is not perfectly clean
    for tag in tw.feature_names:
        ct = component_type(tag)
        if tag in tw.tanks:
            tw.sensor_noise[tag] = 0.3 if plant == "swat" else 0.05
        elif ct == "flow":
            tw.sensor_noise[tag] = 0.01
    return tw

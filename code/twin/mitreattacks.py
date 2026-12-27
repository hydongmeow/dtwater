"""
mitreattacks.py
===============
Standardised attack module for the digital twin, keyed on MITRE ATT&CK® for ICS
(https://attack.mitre.org/matrices/ics/ — technique IDs as of ATT&CK v19.2).

Compared with attacks.py (ad-hoc kinds: bias / stuck / actuator …) every
injected effect here is a *technique* with a tactic, an expected impact, and a
documented process-level realisation in the twin.  The runtime interface is
the same as ``attacks.AttackSpec`` (``active``, ``apply``, ``apply_offline``,
``describe``), plus ``on_step`` which the twin calls every second so an
effect can set up, tick, and tear down (restore parameters / rules).

    from twin.mitreattacks import MitreAttack, MitreCampaign, TECHNIQUES
    a = MitreAttack("T1692.002", ["LIT101"], start=800, duration=300,
                    params={"mode": "stuck", "value": 1050}, feed_controller=True)
    X, y = twin.run(3000, attacks=[a], return_labels=True)
    a.impacts(twin)              → observed Impact-tactic technique IDs

Design in one line: *technique = which tactic's action*, *effect = how the
twin realises it*, *impact = what the twin's true state shows afterwards*.
The same technique can use several effect modes (a spoofed reporting message
can be bias / stuck / replay), which is what the ``params`` dict selects.
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .topology import component_type, group_tags, is_actuator

# ── tactics (the columns of the ICS matrix, left → right) ─────────────────────

TACTICS: "Dict[str, str]" = {
    "TA0108": "Initial Access",
    "TA0104": "Execution",
    "TA0110": "Persistence",
    "TA0111": "Privilege Escalation",
    "TA0103": "Evasion",
    "TA0102": "Discovery",
    "TA0109": "Lateral Movement",
    "TA0100": "Collection",
    "TA0101": "Command and Control",
    "TA0107": "Inhibit Response Function",
    "TA0106": "Impair Process Control",
    "TA0105": "Impact",
}


@dataclass(frozen=True)
class Technique:
    id: str
    name: str
    tactics: Tuple[str, ...]
    scope: str                # "process" (simulated effect) | "precursor" (metadata only) | "impact" (assessed)
    summary: str = ""
    legacy_ids: Tuple[str, ...] = ()

    @property
    def url(self) -> str:
        return "https://attack.mitre.org/techniques/" + self.id.replace(".", "/")


def _T(i, n, t, s, summ="", legacy=(), legacy_ids=()):
    legacy = legacy or legacy_ids
    return Technique(i, n, tuple(t), s, summ, tuple(legacy))


# Only the techniques the twin can realise or that a campaign records as context.
TECHNIQUES: Dict[str, Technique] = {t.id: t for t in [
    # ── process-affecting: realised as effects on the twin ───────────────────
    _T("T1692.002", "Unauthorized Message: Reporting Message", ["TA0103", "TA0106"], "process",
       "spoof a sensor's reported value (bias / stuck / scale / drift / noise / replay)", ["T0856"]),
    _T("T1692.001", "Unauthorized Message: Command Message", ["TA0106"], "process",
       "force a pump/valve command from a rogue master, bypassing controller logic", ["T0855"]),
    _T("T1691.002", "Block Operational Technology Message: Reporting Message", ["TA0107"], "process",
       "sensor reports stop arriving → historian/HMI hold the last value", ["T0804"]),
    _T("T1691.001", "Block Operational Technology Message: Command Message", ["TA0107"], "process",
       "controller commands never reach the actuator → actuator freezes", ["T0803"]),
    _T("T1695", "Block Communications", ["TA0107"], "process",
       "a whole stage loses its link: reports AND commands frozen"),
    _T("T0835", "Manipulate I/O Image", ["TA0107"], "process",
       "input image: controller reads a fake value while the historian sees the truth; "
       "output image: actuator physically forced while its status report shows the old state"),
    _T("T0836", "Modify Parameter", ["TA0106"], "process",
       "change a controller set point (LL/L/H/HH) or an actuator parameter (rated flow, response time)"),
    _T("T0889", "Modify Program", ["TA0106"], "process",
       "disable or invert a control rule, or break a follow relation"),
    _T("T0821", "Modify Controller Tasking", ["TA0104"], "process",
       "same realisation as T0889 (rule disabled), recorded under Execution", ["T0833"]),
    _T("T0858", "Change Operating Mode", ["TA0104", "TA0103", "TA0107"], "process",
       "controller to MANUAL: rules for the targets disabled and commands held"),
    _T("T0816", "Device Restart/Shutdown", ["TA0107"], "process",
       "stage controller off: all its actuators de-energised; optional restart after `restart_after` s"),
    _T("T0806", "Brute Force I/O", ["TA0106"], "process",
       "toggle an actuator repeatedly every `period` s"),
    _T("T0814", "Denial of Service", ["TA0107"], "process",
       "device unresponsive: its commands and reports both freeze"),
    _T("T0815", "Denial of View", ["TA0107"], "process",
       "reports of the targets freeze (stage-wide T1691.002)"),
    _T("T0813", "Denial of Control", ["TA0107"], "process",
       "commands to the targets are ignored (stage-wide T1691.001)"),
    _T("T0878", "Alarm Suppression", ["TA0107"], "process",
       "reports replaced by a replay of the pre-attack normal window (Stuxnet-style)"),
    _T("T0838", "Modify Alarm Settings", ["TA0107"], "process",
       "reports clamped inside the alarm band [L, H] so no alarm can trigger"),
    _T("T0830", "Adversary-in-the-Middle", ["TA0101", "TA0100"], "process",
       "composite: spoof reporting on sensors + inject commands on actuators of the same link"),
    _T("T0848", "Rogue Master", ["TA0108"], "process",
       "composite: a second master issues commands to several actuators at once"),
    # ── impacts: assessed from the twin's TRUE state after the run ───────────
    _T("T0831", "Manipulation of Control", ["TA0105"], "impact"),
    _T("T0832", "Manipulation of View", ["TA0105"], "impact"),
    _T("T0827", "Loss of Control", ["TA0105"], "impact"),
    _T("T0829", "Loss of View", ["TA0105"], "impact"),
    _T("T0826", "Loss of Availability", ["TA0105"], "impact"),
    _T("T0828", "Loss of Productivity and Revenue", ["TA0105"], "impact"),
    _T("T0837", "Loss of Protection", ["TA0105"], "impact"),
    _T("T0880", "Loss of Safety", ["TA0105"], "impact"),
    _T("T0879", "Damage to Property", ["TA0105"], "impact"),
    # ── precursors: recorded in a campaign's kill chain, no process effect ───
    _T("T0883", "Internet Accessible Device", ["TA0108"], "precursor"),
    _T("T0822", "External Remote Services", ["TA0108"], "precursor"),
    _T("T0847", "Replication Through Removable Media", ["TA0108"], "precursor"),
    _T("T0865", "Spearphishing Attachment", ["TA0108"], "precursor"),
    _T("T0862", "Supply Chain Compromise", ["TA0108"], "precursor"),
    _T("T0859", "Valid Accounts", ["TA0110", "TA0109"], "precursor"),
    _T("T1694", "Insecure Credentials", ["TA0110", "TA0109"], "precursor", legacy_ids=["T0812", "T0891"]),
    _T("T0886", "Remote Services", ["TA0109"], "precursor"),
    _T("T0866", "Exploitation of Remote Services", ["TA0108", "TA0109"], "precursor"),
    _T("T0846", "Remote System Discovery", ["TA0102"], "precursor"),
    _T("T0888", "Remote System Information Discovery", ["TA0102"], "precursor"),
    _T("T0842", "Network Sniffing", ["TA0102"], "precursor"),
    _T("T0861", "Point & Tag Identification", ["TA0100"], "precursor"),
    _T("T0801", "Monitor Process State", ["TA0100"], "precursor"),
    _T("T0845", "Program Upload", ["TA0100"], "precursor"),
    _T("T0877", "I/O Image", ["TA0100"], "precursor"),
    _T("T0843", "Program Download", ["TA0109"], "precursor"),
    _T("T0871", "Execution through API", ["TA0104"], "precursor"),
    _T("T0869", "Standard Application Layer Protocol", ["TA0101"], "precursor"),
    _T("T0885", "Commonly Used Port", ["TA0101"], "precursor"),
    _T("T0849", "Masquerading", ["TA0103"], "precursor"),
    _T("T0872", "Indicator Removal on Host", ["TA0103"], "precursor"),
    _T("T1693", "Modify Firmware", ["TA0110", "TA0106", "TA0107"], "precursor", legacy_ids=["T0857", "T0839"]),
]}

LEGACY = {old: t.id for t in TECHNIQUES.values() for old in t.legacy_ids}


def resolve(tid: str) -> Technique:
    tid = LEGACY.get(tid, tid)
    if tid not in TECHNIQUES:
        raise KeyError(f"{tid} is not a technique this module realises; see TECHNIQUES")
    return TECHNIQUES[tid]


# expected score-term signature (documentation + evaluation grouping)
SIGNATURE = {
    "T1692.002": "MSE spike on the channel; PC (mass balance / rate) at transitions and, for stuck-at, "
                 "throughout; PC also fires downstream if the controller is fed",
    "T1692.001": "physically consistent → MSE on the actuator + downstream levels; PC only when a level "
                 "leaves its bounds",
    "T1691.002": "PC mass-balance (level frozen while flows continue); MSE grows as truth drifts away",
    "T1691.001": "physically consistent; MSE on unusual actuator timing; PC bounds if a tank overfills",
    "T1695": "PC mass-balance on the stage's tanks + MSE across the stage",
    "T0835": "input side: historian sees the truth, so MSE/PC fire only through the controller's wrong "
             "decisions; output side: PC actuator↔flow rule (status says off, flow says on)",
    "T0836": "slow: MSE on level cycling amplitude/period; PC bounds only if set point exceeds HH",
    "T0889": "physically consistent; MSE on control timing; PC bounds on overflow/dry-run",
    "T0821": "as T0889",
    "T0858": "as T1691.001 (held state) — PC bounds when the held state overfills/empties a tank",
    "T0816": "MSE on all stage actuators + flows; PC actuator↔flow when flows ramp down",
    "T0806": "MSE/MAE from chatter on the actuator and its flow; PC rate-limit on the tank",
    "T0814": "as T1695",
    "T0815": "as T1691.002 over a stage",
    "T0813": "as T1691.001 over a stage",
    "T0878": "reports look normal (replay) → only PC catches it (replayed level vs live flows) unless "
             "replay covers the flows too, then only downstream stages show MSE",
    "T0838": "MSE small; PC mass-balance when the clamped level stops moving with the flows",
    "T0830": "MSE + PC together (spoof + command on one link) — the 'coordinated attack' signature",
    "T0848": "MSE on several actuators at once; PC bounds when tanks overflow",
}


# ── target helpers ────────────────────────────────────────────────────────────

def expand_targets(targets: Sequence[str], twin) -> List[str]:
    """tags, or stage keys ('P3'), or 'sensors:P3' / 'actuators:P3' → concrete tags."""
    groups = group_tags(list(twin.feature_names), twin.spec.plant)
    out: List[str] = []
    for tgt in targets:
        if tgt in twin.idx:
            out.append(tgt)
        elif ":" in tgt:
            kind, stage = tgt.split(":", 1)
            tags = groups.get(stage, [])
            out += [t for t in tags if (is_actuator(t) if kind.startswith("act") else not is_actuator(t))]
        elif tgt in groups:
            out += groups[tgt]
        else:
            raise KeyError(f"target {tgt!r} is neither a tag nor a stage of {twin.spec.plant}")
    return list(dict.fromkeys(out))


PRODUCT_FLOWS = {"swat": ["FIT401", "FIT501"], "wadi": ["2_FIT_002_PV", "2_FIT_003_PV"]}


def _fake(mode: str, v: float, t: int, start: int, p: dict, rng, history: Optional[deque], idx: int) -> float:
    if mode == "bias":
        return v + p.get("bias", 0.0)
    if mode == "stuck":
        return p.get("value", v)
    if mode == "scale":
        return v * p.get("factor", 1.0)
    if mode == "drift":
        return v + p.get("slope", 0.0) * (t - start)
    if mode == "noise":
        return v + rng.normal(0.0, p.get("sigma", 0.0))
    if mode == "replay":
        L = int(p.get("replay_len", 300))
        if history and len(history) >= L:
            k = (t - start) % L
            return float(history[len(history) - L + k][idx])
        return v
    raise ValueError(f"unknown spoof mode {mode}")


# ── effects ───────────────────────────────────────────────────────────────────

class Effect:
    """setup() once when the window opens, step() every active second, teardown() once at the end."""

    def setup(self, twin, a: "MitreAttack"): ...
    def step(self, twin, a: "MitreAttack", obs: np.ndarray) -> np.ndarray: return obs
    def teardown(self, twin, a: "MitreAttack"): ...


class SpoofReport(Effect):
    def step(self, twin, a, obs):
        obs = obs.copy()
        mode = a.params.get("mode", "bias")
        for tag in a.tags:
            i = twin.idx.get(tag)
            if i is None or is_actuator(tag):
                continue
            fake = _fake(mode, float(obs[i]), twin.t, a.start, a.params, twin.rng, twin.history, i)
            obs[i] = fake
            if a.feed_controller and tag in twin.tanks:
                twin.obs_override[tag] = fake
        return obs


class ForceCommand(Effect):
    def step(self, twin, a, obs):
        v = float(a.params.get("value", 1.0))
        for tag in a.tags:
            if tag in twin.acts:
                twin.forced[tag] = (v, a.end)
        return obs


class FreezeReport(Effect):
    """reports hold their last pre-attack value (block reporting / denial of view)."""
    def setup(self, twin, a):
        last = twin.last_obs if twin.last_obs is not None else twin.observe()
        a.state["frozen"] = {t: float(last[twin.idx[t]]) for t in a.tags if t in twin.idx}

    def step(self, twin, a, obs):
        obs = obs.copy()
        for t, v in a.state["frozen"].items():
            obs[twin.idx[t]] = v
        return obs


class FreezeCommand(Effect):
    """actuators keep the command they had when the link went down."""
    def setup(self, twin, a):
        for t in a.tags:
            if t in twin.acts:
                twin.forced[t] = (float(twin.cmd[t]), a.end)


class BlockLink(Effect):
    def __init__(self):
        self.r, self.c = FreezeReport(), FreezeCommand()
    def setup(self, twin, a):
        self.r.setup(twin, a); self.c.setup(twin, a)
    def step(self, twin, a, obs):
        return self.r.step(twin, a, obs)


class IOImage(Effect):
    """side='input': controller reads the fake, historian sees truth.
       side='output': physical state forced to `value`, status report frozen at the old state."""
    def setup(self, twin, a):
        if a.params.get("side", "input") == "output":
            last = twin.last_obs if twin.last_obs is not None else twin.observe()
            a.state["report"] = {t: float(last[twin.idx[t]]) for t in a.tags if t in twin.acts}

    def step(self, twin, a, obs):
        if a.params.get("side", "input") == "input":
            mode = a.params.get("mode", "bias")
            for tag in a.tags:
                if tag in twin.tanks:
                    truth = twin.level[tag]
                    twin.obs_override[tag] = _fake(mode, truth, twin.t, a.start, a.params, twin.rng,
                                                   twin.history, twin.idx[tag])
            return obs                                 # historian unchanged
        obs = obs.copy()
        for tag, rep in a.state.get("report", {}).items():
            twin.forced[tag] = (float(a.params.get("value", 1.0)), a.end)
            obs[twin.idx[tag]] = rep
        return obs


class ModifyParameter(Effect):
    """params: {"param": "H", "value": 1150} or {"param": "H", "delta": +200}; on actuators: rated / response_time."""
    def setup(self, twin, a):
        a.state["orig"] = {}
        prm = a.params.get("param", "H")
        for tag in a.tags:
            obj = twin.tanks.get(tag) or twin.acts.get(tag)
            if obj is None or not hasattr(obj, prm):
                continue
            a.state["orig"][tag] = getattr(obj, prm)
            new = a.params["value"] if "value" in a.params else getattr(obj, prm) + a.params.get("delta", 0.0)
            setattr(obj, prm, float(new))

    def teardown(self, twin, a):
        prm = a.params.get("param", "H")
        for tag, v in a.state.get("orig", {}).items():
            setattr(twin.tanks.get(tag) or twin.acts.get(tag), prm, v)


class ModifyProgram(Effect):
    """mode: 'disable' (rule removed → actuator keeps last command), 'invert' (on/off conditions swapped),
       'unfollow' (follower detached from its leader, held at `value`)."""
    def setup(self, twin, a):
        a.state["rules"], a.state["follows"] = {}, {}
        mode = a.params.get("mode", "disable")
        for tag in a.tags:
            if tag in twin.rules:
                r = twin.rules[tag]
                a.state["rules"][tag] = r
                if mode == "invert":
                    from .simulator import Rule
                    twin.rules[tag] = Rule(tag, r.off_cond, r.on_cond)
                else:
                    del twin.rules[tag]
            if tag in twin.follows and mode == "unfollow":
                a.state["follows"][tag] = twin.follows.pop(tag)
                twin.forced[tag] = (float(a.params.get("value", 1.0)), a.end)

    def teardown(self, twin, a):
        twin.rules.update(a.state.get("rules", {}))
        twin.follows.update(a.state.get("follows", {}))


class ManualMode(Effect):
    def __init__(self):
        self.prog, self.cmd = ModifyProgram(), FreezeCommand()
    def setup(self, twin, a):
        a.params.setdefault("mode", "disable")
        self.prog.setup(twin, a); self.cmd.setup(twin, a)
    def teardown(self, twin, a):
        self.prog.teardown(twin, a)


class Shutdown(Effect):
    def step(self, twin, a, obs):
        restart = a.params.get("restart_after")
        if restart is not None and twin.t >= a.start + int(restart):
            return obs                                  # device back: controller resumes
        for tag in a.tags:
            if tag in twin.acts:
                twin.forced[tag] = (0.0, twin.t + 1)
        return obs


class BruteForceIO(Effect):
    def step(self, twin, a, obs):
        period = max(int(a.params.get("period", 10)), 1)
        v = 1.0 if ((twin.t - a.start) // period) % 2 == 0 else 0.0
        for tag in a.tags:
            if tag in twin.acts:
                twin.forced[tag] = (v, twin.t + 1)
        return obs


class ReplayReports(Effect):
    """alarm suppression: every target reports a loop of the last `replay_len` normal seconds."""
    def step(self, twin, a, obs):
        obs = obs.copy()
        L = int(a.params.get("replay_len", 300))
        if twin.history and len(twin.history) >= L:
            k = (twin.t - a.start) % L
            src = twin.history[len(twin.history) - L + k]
            for tag in a.tags:
                if tag in twin.idx:
                    obs[twin.idx[tag]] = src[twin.idx[tag]]
        return obs


class ClampAlarmBand(Effect):
    def step(self, twin, a, obs):
        obs = obs.copy()
        for tag in a.tags:
            if tag in twin.tanks:
                tk = twin.tanks[tag]
                lo, hi = a.params.get("lo", tk.L), a.params.get("hi", tk.H)
                obs[twin.idx[tag]] = float(np.clip(obs[twin.idx[tag]], lo, hi))
        return obs


class AiTM(Effect):
    def __init__(self):
        self.spoof, self.cmd = SpoofReport(), ForceCommand()
    def step(self, twin, a, obs):
        obs = self.spoof.step(twin, a, obs)
        return self.cmd.step(twin, a, obs)


EFFECTS: Dict[str, Callable[[], Effect]] = {
    "T1692.002": SpoofReport, "T1692.001": ForceCommand, "T1691.002": FreezeReport,
    "T1691.001": FreezeCommand, "T1695": BlockLink, "T0835": IOImage, "T0836": ModifyParameter,
    "T0889": ModifyProgram, "T0821": ModifyProgram, "T0858": ManualMode, "T0816": Shutdown,
    "T0806": BruteForceIO, "T0814": BlockLink, "T0815": FreezeReport, "T0813": FreezeCommand,
    "T0878": ReplayReports, "T0838": ClampAlarmBand, "T0830": AiTM, "T0848": ForceCommand,
}


# ── the attack ────────────────────────────────────────────────────────────────

@dataclass
class MitreAttack:
    technique: str
    targets: List[str]
    start: int
    duration: int
    params: Dict = field(default_factory=dict)
    feed_controller: bool = True
    tactic: Optional[str] = None            # override when a technique spans several tactics
    name: str = ""
    # runtime
    tags: List[str] = field(default_factory=list, repr=False)
    state: Dict = field(default_factory=dict, repr=False)
    trace: List = field(default_factory=list, repr=False)
    baseline: deque = field(default_factory=lambda: deque(maxlen=600), repr=False)

    def __post_init__(self):
        self.tech = resolve(self.technique)
        self.technique = self.tech.id
        if self.tech.scope != "process":
            raise ValueError(f"{self.technique} ({self.tech.name}) has no process effect; "
                             f"use it in MitreCampaign.chain instead")
        self.tactic = self.tactic or self.tech.tactics[-1]
        self.effect = EFFECTS[self.technique]()
        self._armed = self._done = False
        if not self.name:
            self.name = f"{self.technique} {self.tech.name.split(': ')[-1]} → {','.join(self.targets)}"

    @property
    def end(self) -> int:
        return self.start + self.duration

    def active(self, t: int) -> bool:
        return self.start <= t < self.end

    # ── twin hooks ───────────────────────────────────────────────────────────
    def on_step(self, twin, obs: np.ndarray) -> np.ndarray:
        """called by DigitalTwin.step EVERY second (before apply)."""
        t = twin.t
        if t < self.start:
            self.baseline.append(self._throughput(twin))
            return obs
        if not self._armed:
            self.tags = expand_targets(self.targets, twin)
            self.effect.setup(twin, self)
            self._armed = True
        if t < self.end:
            obs = self.effect.step(twin, self, obs)
            self.trace.append((t, dict(twin.level), self._throughput(twin)))
            return obs
        if not self._done:
            self.effect.teardown(twin, self)
            self._done = True
        return obs

    def apply(self, twin, obs):            # compatibility with attacks.AttackSpec — work is in on_step
        return obs

    def _throughput(self, twin) -> float:
        tags = [f for f in PRODUCT_FLOWS.get(twin.spec.plant, []) if f in twin.flow] or list(twin.flow)
        return float(sum(twin.flow.get(f, 0.0) for f in tags))

    def reset(self):
        self._armed = self._done = False
        self.state, self.trace = {}, []
        self.baseline.clear()

    # ── offline (data-only techniques on recorded arrays) ────────────────────
    OFFLINE = {"T1692.002": "spoof", "T1691.002": "freeze", "T0815": "freeze", "T0878": "replay", "T0838": "clamp",
               "T1692.001": "force", "T0848": "force"}

    def apply_offline(self, X: np.ndarray, features: List[str], rng=None,
                      off_value=1.0, on_value=2.0) -> np.ndarray:
        kind = self.OFFLINE.get(self.technique)
        if kind is None:
            raise ValueError(f"{self.technique} changes controller/physics state; it can only run on the twin")
        rng = rng or np.random.default_rng(0)
        X = X.copy(); F = {t: i for i, t in enumerate(features)}
        a, b = max(self.start, 0), min(self.end, len(X))
        tags = [t for t in self.targets if t in F]
        for tag in tags:
            j = F[tag]
            if kind == "spoof":
                hist = deque(X[max(a - 3600, 0):a].tolist(), maxlen=3600)
                for t in range(a, b):
                    X[t, j] = _fake(self.params.get("mode", "bias"), float(X[t, j]), t, a, self.params, rng, hist, j)
            elif kind == "freeze":
                X[a:b, j] = X[a - 1, j] if a > 0 else X[a, j]
            elif kind == "replay":
                L = int(self.params.get("replay_len", 300))
                src = X[max(a - L, 0):a, j]
                for t in range(a, b):
                    X[t, j] = src[(t - a) % len(src)]
            elif kind == "clamp":
                X[a:b, j] = np.clip(X[a:b, j], self.params.get("lo", -np.inf), self.params.get("hi", np.inf))
            elif kind == "force":
                X[a:b, j] = on_value if float(self.params.get("value", 1.0)) > 0.5 else off_value
        return X

    # ── impact assessment (Impact tactic, from the twin's TRUE state) ────────
    def impacts(self, twin) -> Dict[str, str]:
        """observed impact technique IDs → evidence, using the trace recorded while active."""
        out: Dict[str, str] = {}
        tid = self.technique
        if tid in ("T1692.002", "T0835", "T0878", "T0838", "T1691.002", "T0815", "T0830"):
            out["T0832"] = "reported values differed from the process state"
        if tid in ("T1691.002", "T0815", "T1695", "T0814"):
            out["T0829"] = f"reports frozen for {len(self.tags)} tag(s) for {self.duration} s"
        if tid in ("T1692.001", "T0835", "T0836", "T0889", "T0821", "T0806", "T0830", "T0848") \
                or (tid == "T1692.002" and self.feed_controller):
            out["T0831"] = "controller/actuator behaviour altered by the adversary"
        if tid in ("T1691.001", "T0813", "T0858", "T1695", "T0814", "T0816"):
            out["T0827"] = "operator commands could not reach the actuators"
        if self.trace:
            lv = {k: np.array([s[1][k] for s in self.trace]) for k in twin.tanks}
            for k, arr in lv.items():
                tk = twin.tanks[k]
                # attribute an excursion to THIS attack only if the tank was inside its band when
                # the attack began (an overflow inherited from an earlier attack is not its impact)
                eps = 1e-3 * max(tk.hi - tk.lo, 1e-6)
                started_safe = (tk.LL <= arr[0] <= tk.HH) and (tk.lo + eps < arr[0] < tk.hi - eps)
                if started_safe and (arr.max() > tk.HH or arr.min() < tk.LL):
                    out["T0880"] = f"{k} outside safe band [{tk.LL:.0f}, {tk.HH:.0f}] (min {arr.min():.0f}, max {arr.max():.0f})"
                if started_safe and (arr.max() >= tk.hi - 1e-6 or arr.min() <= tk.lo + 1e-6):
                    out["T0879"] = f"{k} hit its physical limit (overflow / dry run)"
                    out["T0837"] = "interlock did not prevent the excursion"
                elif not started_safe:
                    out.setdefault("_note", f"{k} was already outside its band when the attack began (inherited)")
            thr = np.array([s[2] for s in self.trace])
            if len(self.baseline) > 30 and thr.mean() < 0.7 * (np.mean(self.baseline) + 1e-9):
                out["T0828"] = f"product flow {thr.mean():.2f} vs baseline {np.mean(self.baseline):.2f}"
            if len(self.baseline) > 30 and thr.mean() < 0.1 * (np.mean(self.baseline) + 1e-9):
                out["T0826"] = "no product delivered during the attack"
        return out

    def describe(self) -> str:
        p = ", ".join(f"{k}={v}" for k, v in self.params.items())
        fc = (", controller fed" if self.feed_controller else ", historian only") \
            if self.technique in ("T1692.002", "T0830") else ""
        return (f"{self.technique} {self.tech.name} [{TACTICS[self.tactic]}] on {', '.join(self.targets)} "
                f"t={self.start}..{self.end} {p}{fc}")

    def to_dict(self) -> Dict:
        return dict(technique=self.technique, name=self.tech.name, tactic=self.tactic,
                    tactic_name=TACTICS[self.tactic], targets=self.targets, start=self.start,
                    duration=self.duration, params=self.params, feed_controller=self.feed_controller,
                    url=self.tech.url)


def labels_for(attacks: Sequence[MitreAttack], n: int, t0: int = 0) -> np.ndarray:
    y = np.zeros(n, dtype=np.int8)
    for a in attacks:
        y[max(a.start - t0, 0):max(min(a.end - t0, n), 0)] = 1
    return y


# ── campaigns (kill chains) ───────────────────────────────────────────────────

@dataclass
class MitreCampaign:
    """ordered kill chain: precursor techniques are metadata, process techniques run on the twin."""
    name: str
    chain: List[str] = field(default_factory=list)        # precursor technique IDs, in order
    attacks: List[MitreAttack] = field(default_factory=list)
    description: str = ""

    def techniques(self) -> List[Technique]:
        return [resolve(t) for t in self.chain] + [a.tech for a in self.attacks]

    def tactics_covered(self) -> List[str]:
        seen = []
        for t in self.techniques():
            for ta in t.tactics:
                if ta not in seen:
                    seen.append(ta)
        return sorted(seen, key=list(TACTICS).index)

    def matrix(self) -> Dict[str, List[str]]:
        m = {ta: [] for ta in TACTICS}
        for t in self.techniques():
            for ta in t.tactics:
                if t.id not in m[ta]:
                    m[ta].append(t.id)
        return m

    def run(self, twin, n: int):
        for a in self.attacks:
            a.reset()
        X, y = twin.run(n, attacks=self.attacks, return_labels=True)
        return X, y

    def report(self, twin) -> str:
        lines = [f"campaign: {self.name}", f"  tactics: {', '.join(TACTICS[t] for t in self.tactics_covered())}"]
        for t in self.chain:
            tt = resolve(t)
            lines.append(f"  [precursor] {tt.id} {tt.name} ({'/'.join(TACTICS[x] for x in tt.tactics)})")
        for a in self.attacks:
            imp = a.impacts(twin)
            lines.append(f"  [process]   {a.describe()}")
            for k, v in imp.items():
                lines.append(f"       note: {v}" if k.startswith("_") else f"       impact {k} {TECHNIQUES[k].name}: {v}")
        return "\n".join(lines)

    def navigator_layer(self, name: Optional[str] = None) -> Dict:
        """ATT&CK Navigator layer JSON (domain ics-attack) — open at mitre-attack.github.io/attack-navigator."""
        techs = []
        for t in self.chain:
            techs.append({"techniqueID": resolve(t).id, "score": 1, "color": "#a8dadc", "comment": "precursor"})
        for a in self.attacks:
            techs.append({"techniqueID": a.technique, "score": 3, "color": "#e76f51", "comment": a.describe()})
        return {"name": name or self.name, "versions": {"attack": "19", "navigator": "5.1.0", "layer": "4.5"},
                "domain": "ics-attack", "description": self.description,
                "techniques": [t for t in techs if t["techniqueID"] in TECHNIQUES]}

    def navigator_layer_with_impacts(self, twin, name=None) -> Dict:
        layer = self.navigator_layer(name)
        for a in self.attacks:
            for k, v in a.impacts(twin).items():
                if k.startswith("_"):
                    continue
                layer["techniques"].append({"techniqueID": k, "score": 2, "color": "#f4a261", "comment": v})
        return layer

    def save_layer(self, path: str, twin=None):
        layer = self.navigator_layer_with_impacts(twin) if twin is not None else self.navigator_layer()
        with open(path, "w") as f:
            json.dump(layer, f, indent=2)


# ── reference scenarios ───────────────────────────────────────────────────────

def scenario_library(twin, t0: Optional[int] = None) -> List[MitreCampaign]:
    """Pre-built campaigns per plant. Times are relative to t0 (default: twin.t)."""
    t0 = twin.t if t0 is None else t0
    P = twin.spec.plant
    # twin.acts / twin.tanks come from the FULL physics spec; twin.idx is scoped to
    # whichever tags survived this run's real dataset (constant columns get dropped
    # in data.py), so a spec-only actuator like a duty/standby twin with no reported
    # status tag is not a valid attack target — filter to tags the twin can observe.
    lv = [t for t in twin.tanks if t in twin.idx]
    pumps = [a for a, act in twin.acts.items() if act.kind == "pump" and act.flow and a in twin.idx]
    valves = [a for a, act in twin.acts.items() if act.kind == "valve" and act.flow and a in twin.idx]
    L0, P0, V0 = lv[0], pumps[0], valves[0]
    tk0 = twin.tanks[L0]
    stage_of_L0 = next(s for s, tags in group_tags(list(twin.feature_names), P).items() if L0 in tags)
    recon = ["T0883", "T0859", "T0861", "T0801"]
    return [
        MitreCampaign("overflow-by-spoof", recon + ["T0871"],
                      [MitreAttack("T1692.002", [L0], t0 + 600, 1500, {"mode": "stuck", "value": tk0.LL - 0.2 * (tk0.L - tk0.LL)},
                                   feed_controller=True)],
                      "level reported below LL → outlet pump interlocked OFF while the inlet stays open → overflow "
                      "(SWaT attack #33/#36 pattern)"),
        MitreCampaign("rogue-master-pump-off", recon + ["T0848"],
                      [MitreAttack("T1692.001", [P0], t0 + 600, 300, {"value": 0.0})],
                      "raw-water pump forced off from a second master (SWaT #34 pattern)"),
        MitreCampaign("stuxnet-style-replay", recon + ["T0843", "T0849"],
                      [MitreAttack("T0878", ["sensors:" + stage_of_L0], t0 + 700, 400, {"replay_len": 300}),
                       MitreAttack("T1692.001", [V0], t0 + 700, 400, {"value": 1.0})],
                      "operator sees a replayed normal window while a valve is held open"),
        MitreCampaign("io-image-input", recon,
                      [MitreAttack("T0835", [L0], t0 + 600, 300, {"side": "input", "mode": "bias", "bias": 0.4 * (tk0.H - tk0.L)})],
                      "PLC reads a biased level, historian shows the truth: only the controller's decisions are wrong"),
        MitreCampaign("set-point-creep", recon + ["T0843"],
                      [MitreAttack("T0836", [L0], t0 + 300, 1200, {"param": "H", "value": tk0.HH * 1.02})],
                      "high set point pushed above HH by an online edit; the tank cycles into the unsafe band"),
        MitreCampaign("logic-invert", recon + ["T0843"],
                      [MitreAttack("T0889", [P0], t0 + 600, 300, {"mode": "invert"})],
                      "pump rule inverted: runs when the tank is low, stops when it is high"),
        MitreCampaign("stage-blackout", recon + ["T0866"],
                      [MitreAttack("T1695", [stage_of_L0], t0 + 600, 240)],
                      "stage loses comms: frozen reports + frozen commands"),
        MitreCampaign("io-chatter", recon,
                      [MitreAttack("T0806", [V0], t0 + 600, 240, {"period": 8})],
                      "inlet valve toggled every 8 s"),
        MitreCampaign("aitm-link", recon + ["T0842", "T0830"],
                      [MitreAttack("T0830", [L0, P0], t0 + 600, 300, {"mode": "bias", "bias": 0.3 * (tk0.H - tk0.L), "value": 1.0})],
                      "AiTM on one fieldbus link: level spoofed and pump commanded together"),
        MitreCampaign("controller-shutdown", recon + ["T0816"],
                      [MitreAttack("T0816", ["actuators:" + stage_of_L0], t0 + 600, 200, {"restart_after": 120})],
                      "stage PLC power-cycled: actuators de-energised, restart after 120 s"),
    ]


def random_mitre_campaign(twin, n: int, n_attacks: int = 6, seed: int = 0) -> List[MitreAttack]:
    """mixed technique campaign spread over n steps (drop-in for attacks.random_attack_campaign)."""
    rng = np.random.default_rng(seed)
    # see scenario_library() for why this filters to twin.idx
    lv = [t for t in twin.tanks if t in twin.idx]
    pumps = [a for a, act in twin.acts.items() if act.kind == "pump" and act.flow and a in twin.idx]
    valves = [a for a, act in twin.acts.items() if act.kind == "valve" and act.flow and a in twin.idx]
    slots = np.linspace(0, n, n_attacks + 2)[1:-1].astype(int)
    out = []
    menu = ["T1692.002", "T1692.001", "T1691.002", "T0835", "T0836", "T0889", "T0806", "T0878", "T0830", "T0816"]
    for i, s in enumerate(slots):
        tid = menu[i % len(menu)]
        start, dur = twin.t + int(s) + int(rng.integers(-60, 60)), int(rng.integers(150, 400))
        L = rng.choice(lv); tk = twin.tanks[L]; Pm = rng.choice(pumps); V = rng.choice(valves)
        span = tk.H - tk.L
        if tid == "T1692.002":
            mode = rng.choice(["stuck", "bias", "drift", "replay"])
            p = {"stuck": {"mode": "stuck", "value": tk.H + 0.5 * (tk.HH - tk.H)}, "bias": {"mode": "bias", "bias": -0.5 * span},
                 "drift": {"mode": "drift", "slope": -span / dur}, "replay": {"mode": "replay", "replay_len": 200}}[mode]
            out.append(MitreAttack(tid, [L], start, dur, p, feed_controller=bool(rng.random() < 0.7)))
        elif tid == "T1692.001":
            out.append(MitreAttack(tid, [Pm], start, dur, {"value": float(rng.integers(0, 2))}))
        elif tid == "T1691.002":
            out.append(MitreAttack(tid, [L], start, dur))
        elif tid == "T0835":
            out.append(MitreAttack(tid, [L], start, dur, {"side": rng.choice(["input", "output"]), "mode": "bias",
                                                          "bias": 0.4 * span, "value": 1.0}) if rng.random() < 0.5
                       else MitreAttack(tid, [Pm], start, dur, {"side": "output", "value": 0.0}))
        elif tid == "T0836":
            out.append(MitreAttack(tid, [L], start, dur, {"param": "H", "value": tk.HH * 1.02}))
        elif tid == "T0889":
            # twin.rules is keyed over the full spec too; same twin.idx filter as above
            tgt = Pm if Pm in twin.rules else next((a for a in twin.rules if a in twin.idx), Pm)
            out.append(MitreAttack(tid, [tgt], start, dur, {"mode": rng.choice(["disable", "invert"])}))
        elif tid == "T0806":
            out.append(MitreAttack(tid, [V], start, dur, {"period": int(rng.integers(5, 20))}))
        elif tid == "T0878":
            out.append(MitreAttack(tid, [L], start, dur, {"replay_len": 200}))
        elif tid == "T0830":
            out.append(MitreAttack(tid, [L, Pm], start, dur, {"mode": "bias", "bias": 0.3 * span, "value": 1.0}))
        else:
            st_ = next(s_ for s_, tags in group_tags(list(twin.feature_names), twin.spec.plant).items() if L in tags)
            out.append(MitreAttack(tid, ["actuators:" + st_], start, dur, {"restart_after": dur // 2}))
    return out


# ── native SWaT attacks → techniques (Goh et al. 2016 attack list, well-known subset) ─────
SWAT_NATIVE_TECHNIQUES = {
    1: ("T1692.001", ["MV101"], "open MV101 → tank overflow"),
    2: ("T1692.001", ["P102"], "turn on P102"),
    3: ("T1692.002", ["LIT101"], "increase LIT101 by 1 mm/s → underflow"),
    6: ("T1692.002", ["AIT202"], "set AIT202 to 6 → P203 stops"),
    7: ("T1692.002", ["LIT301"], "water level increased above HH → stop inflow"),
    8: ("T1692.002", ["DPIT301"], "set DPIT to >40 kPa → backwash"),
    10: ("T1692.002", ["FIT401"], "set FIT401 to <0.7 → UV shutdown"),
    13: ("T1692.001", ["MV304"], "close MV304 → halt UF"),
    14: ("T1692.001", ["MV303"], "keep MV303 closed → UF stops"),
    16: ("T1692.002", ["LIT301"], "decrease LIT301 by 1 mm/min → overflow"),
    21: ("T0830", ["MV101", "LIT101"], "keep MV101 on, set LIT101 = 700 mm"),
    22: ("T0848", ["UV401", "AIT502", "P501"], "multi-actuator: stop UV, spoof AIT, keep P501 on"),
    26: ("T0830", ["P101", "LIT301"], "P101 off, spoof LIT301 = 801 mm"),
    28: ("T1692.001", ["P302"], "close P302 → stop outflow"),
    30: ("T0848", ["P101", "MV101", "LIT101", "P102"], "coordinated: pumps on, MV101 on, LIT101 spoofed"),
    33: ("T1692.002", ["LIT101"], "set LIT101 above HH"),
    34: ("T1692.001", ["P101"], "turn P101 off"),
    36: ("T1692.002", ["LIT101"], "set LIT101 below LL"),
    41: ("T1692.002", ["LIT301"], "decrease LIT301 by 0.5 mm/s"),
}

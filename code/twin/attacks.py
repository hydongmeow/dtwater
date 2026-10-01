"""
attacks.py
==========
§5.1 custom injection framework + §5.2 native attack replay.

    AttackSpec(kind, tags, start, duration, **params)

    kind = "bias"      v_fake = v_true + bias                  (sensor spoofing)
           "stuck"     v_fake = constant                       (stuck-at)
           "scale"     v_fake = v_true * factor
           "drift"     v_fake = v_true + slope * (t - start)    (slow ramp)
           "noise"     v_fake = v_true + N(0, sigma)
           "actuator"  force pump / valve to `value` (0/1) regardless of the
                       controller → physically consistent downstream anomaly

    feed_controller=True makes the controller read the spoofed value, which is
    how most SWaT attacks work (e.g. spoof LIT101 high → P101 never stops →
    tank empties for real).  False = the attacker only corrupts the historian.

Every spec is applied by the twin inside ``DigitalTwin.step``; the same specs
can also be applied *offline* to a recorded array with ``apply_offline`` so the
detector can be tested on CSV replay + injected attacks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .topology import component_type, is_actuator

KINDS = ("bias", "stuck", "scale", "drift", "noise", "actuator")


@dataclass
class AttackSpec:
    kind: str
    tags: List[str]
    start: int
    duration: int
    params: Dict[str, float] = field(default_factory=dict)
    feed_controller: bool = True
    name: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown attack kind {self.kind}; choose from {KINDS}")
        if not self.name:
            self.name = f"{self.kind}:{','.join(self.tags)}@{self.start}+{self.duration}"

    @property
    def end(self) -> int:
        return self.start + self.duration

    def active(self, t: int) -> bool:
        return self.start <= t < self.end

    # ── fake value for a sensor ──────────────────────────────────────────────
    def _fake(self, v: float, t: int, rng: np.random.Generator) -> float:
        p = self.params
        if self.kind == "bias":
            return v + p.get("bias", 0.0)
        if self.kind == "stuck":
            return p.get("value", v)
        if self.kind == "scale":
            return v * p.get("factor", 1.0)
        if self.kind == "drift":
            return v + p.get("slope", 0.0) * (t - self.start)
        if self.kind == "noise":
            return v + rng.normal(0.0, p.get("sigma", 0.0))
        return v

    # ── online: applied inside the twin ──────────────────────────────────────
    def apply(self, twin, obs: np.ndarray) -> np.ndarray:
        obs = obs.copy()
        for tag in self.tags:
            if self.kind == "actuator":
                if tag in twin.acts:
                    twin.forced[tag] = (float(self.params.get("value", 1.0)), self.end)
                    # the observation already reflects this step; the flip takes
                    # effect physically from the next controller pass
                continue
            i = twin.idx.get(tag)
            if i is None:
                continue
            fake = self._fake(float(obs[i]), twin.t, twin.rng)
            obs[i] = fake
            if self.feed_controller and tag in twin.tanks:
                twin.obs_override[tag] = fake
        return obs

    # ── offline: applied to a recorded array ─────────────────────────────────
    def apply_offline(self, X: np.ndarray, features: List[str],
                      rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or np.random.default_rng(0)
        X = X.copy()
        F = {t: i for i, t in enumerate(features)}
        a, b = max(self.start, 0), min(self.end, len(X))
        for tag in self.tags:
            if tag not in F:
                continue
            j = F[tag]
            if self.kind == "actuator":
                X[a:b, j] = self.params.get("raw_value", self.params.get("value", 1.0))
                continue
            for t in range(a, b):
                X[t, j] = self._fake(float(X[t, j]), t, rng)
        return X

    def describe(self) -> str:
        p = ", ".join(f"{k}={v:g}" for k, v in self.params.items())
        fc = "" if self.kind == "actuator" else (", feeds controller" if self.feed_controller else ", historian only")
        return f"{self.kind} on {', '.join(self.tags)} [t={self.start}..{self.end}) {p}{fc}"


def labels_for(attacks: Sequence[AttackSpec], n: int) -> np.ndarray:
    y = np.zeros(n, dtype=np.int8)
    for a in attacks:
        y[max(a.start, 0):min(a.end, n)] = 1
    return y


# ── campaign generator ────────────────────────────────────────────────────────

def random_attack_campaign(twin, n: int, n_attacks: int = 6, seed: int = 0,
                           min_gap: int = 400) -> List[AttackSpec]:
    """Spread `n_attacks` mixed attacks (spoofing + actuator injection) over n steps."""
    rng = np.random.default_rng(seed)
    levels = list(twin.tanks.keys())
    flows = [a.flow for a in twin.acts.values() if a.flow]
    pumps = [a for a, act in twin.acts.items() if act.kind == "pump" and act.flow]
    valves = [a for a, act in twin.acts.items() if act.kind == "valve" and act.flow]
    t0 = twin.t
    slots = np.linspace(0, n, n_attacks + 2)[1:-1].astype(int)
    out = []
    for i, s in enumerate(slots):
        dur = int(rng.integers(120, 400))
        start = t0 + int(s) + int(rng.integers(-min_gap // 4, min_gap // 4))
        choice = i % 5
        if choice == 0 and levels:
            lv = rng.choice(levels)
            tk = twin.tanks[lv]
            out.append(AttackSpec("stuck", [lv], start, dur, {"value": float(tk.H + 0.6 * (tk.HH - tk.H))},
                                  name=f"spoof {lv} stuck-high (controller fed)"))
        elif choice == 1 and levels:
            lv = rng.choice(levels)
            tk = twin.tanks[lv]
            out.append(AttackSpec("bias", [lv], start, dur, {"bias": -0.5 * (tk.H - tk.L)},
                                  name=f"spoof {lv} bias-low (controller fed)"))
        elif choice == 2 and pumps:
            pu = rng.choice(pumps)
            out.append(AttackSpec("actuator", [pu], start, dur, {"value": 0.0},
                                  name=f"force {pu} OFF"))
        elif choice == 3 and valves:
            va = rng.choice(valves)
            out.append(AttackSpec("actuator", [va], start, dur, {"value": 1.0},
                                  name=f"force {va} OPEN"))
        else:
            fl = rng.choice(flows) if flows else levels[0]
            out.append(AttackSpec("scale", [fl], start, dur, {"factor": 0.0}, feed_controller=False,
                                  name=f"spoof {fl} zero (historian only)"))
    return out


# ── native attacks (§5.2) ─────────────────────────────────────────────────────

def native_segments(y: np.ndarray) -> List[Tuple[int, int]]:
    """[(start, end)] half-open attack segments of a labelled test set."""
    y = np.asarray(y).astype(np.int8)
    d = np.diff(np.concatenate([[0], y, [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def native_replay_slice(X: np.ndarray, y: np.ndarray, seg_id: int, context: int = 600):
    """Window around native attack `seg_id` with `context` normal seconds either side."""
    segs = native_segments(y)
    a, b = segs[seg_id]
    lo, hi = max(a - context, 0), min(b + context, len(X))
    return X[lo:hi], y[lo:hi], (a - lo, b - lo)

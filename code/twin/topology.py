"""
topology.py
===========
Process alignment for the two plants.  Everything the UI, the simulator and
the stream layer need to know about *where* a tag lives and *what* it is.

    SWaT  (swat_diagram.png)   P1 → P2 → P3 → P4 → P5 → P6, with three
                               return paths out of P6 (backwash → P3,
                               CIP → P5, permeate → distribution → P1)
    WADI  (wadi_diagram.png)   P1 → P2A → P2B → P2C → P3 → P1

Tag naming differs between the plants, so grouping is done by regex rules
that can be overridden per project (``group_tags(..., overrides={tag: stage})``).
"""
from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Stage:
    key: str
    label: str
    units: List[str] = field(default_factory=list)   # boxes in the diagram


@dataclass
class PlantTopology:
    name: str
    stages: "OrderedDict[str, Stage]"
    edges: List[Tuple[str, str, str]]          # (from, to, label)

    def stage_keys(self) -> List[str]:
        return list(self.stages.keys())


SWAT = PlantTopology(
    name="swat",
    stages=OrderedDict([
        ("P1", Stage("P1", "Raw water intake",
                     ["Raw Water Tank", "Raw Water Pump"])),
        ("P2", Stage("P2", "Chemical dosing",
                     ["NaCl", "HCl", "NaOCl", "Static Mixer"])),
        ("P3", Stage("P3", "Ultrafiltration",
                     ["UF Feed Tank", "UF Feed Pump", "Ultrafiltration Unit"])),
        ("P4", Stage("P4", "Dechlorination",
                     ["RO Feed Tank", "RO Feed Pump", "UV Dechlorinator", "NaHSO3"])),
        ("P5", Stage("P5", "Reverse osmosis",
                     ["Cartridge Filter", "RO Pump", "RO Unit"])),
        ("P6", Stage("P6", "Backwash / CIP / distribution",
                     ["UF Backwash Tank+Pump", "RO Permeate Tank+Pump",
                      "CIP Tank+Pump", "Water Distribution"])),
    ]),
    edges=[
        ("P1", "P2", "raw water"),
        ("P2", "P3", "dosed water"),
        ("P3", "P4", "UF permeate"),
        ("P4", "P5", "dechlorinated"),
        ("P5", "P6", "RO permeate / reject"),
        ("P6", "P3", "UF backwash"),
        ("P6", "P5", "CIP"),
        ("P6", "P1", "distribution recycle"),
    ],
)

WADI = PlantTopology(
    name="wadi",
    stages=OrderedDict([
        ("P1", Stage("P1", "Primary grid / raw water",
                     ["NaOCl", "NH4Cl", "Raw Water Tanks", "Raw Water Pump"])),
        ("P2A", Stage("P2A", "Elevated reservoir + dosing",
                      ["Elevated Reservoir Tank 1", "Elevated Reservoir Tank 2",
                       "Inorganic", "Organic", "Static Mixer"])),
        ("P2B", Stage("P2B", "Booster / distribution pipe",
                      ["Double Containment Pipe", "Booster Pump"])),
        ("P2C", Stage("P2C", "Consumer tanks",
                      ["Consumer Tanks 1-6"])),
        ("P3", Stage("P3", "Return water",
                     ["Return Tank", "NaHSO3", "Return Water Pump"])),
    ]),
    edges=[
        ("P1", "P2A", "raw water"),
        ("P2A", "P2B", "mixed water"),
        ("P2B", "P2C", "boosted supply"),
        ("P2C", "P3", "consumer drain"),
        ("P3", "P1", "return water"),
    ],
)

TOPOLOGIES = {"swat": SWAT, "wadi": WADI}


# ── tag → stage ───────────────────────────────────────────────────────────────

_SWAT_STAGE_RE = re.compile(r"^[A-Z]+(\d)\d\d$")     # FIT101, LIT301, P602, UV401

_WADI_RULES = [
    # order matters: first match wins
    (re.compile(r"^1_"), "P1"),
    (re.compile(r"^2A_"), "P2A"),
    (re.compile(r"^2B_"), "P2B"),
    (re.compile(r"^2_LT_"), "P2A"),
    (re.compile(r"^2_FIT_00[1-3]"), "P2A"),
    (re.compile(r"^2_MV_00[1-9]"), "P2A"),
    (re.compile(r"^2_P_00[1-4]"), "P2B"),
    (re.compile(r"^2_(PIT|PIC|DPIT|FIC|MCV_007|PIC_003|SV_)"), "P2B"),
    (re.compile(r"^2_(FQ|MV_[1-6]|MCV_[1-6]|LS_[1-6]|FIT_[1-6]|SV_[1-6])"), "P2C"),
    (re.compile(r"^2_"), "P2B"),
    (re.compile(r"^3_"), "P3"),
    (re.compile(r"^(PLANT|LEAK|TOTAL)"), "P2C"),
]


def stage_of(tag: str, plant: str) -> str:
    plant = plant.lower()
    if plant == "swat":
        m = _SWAT_STAGE_RE.match(tag)
        return f"P{m.group(1)}" if m else "other"
    for rx, stage in _WADI_RULES:
        if rx.match(tag):
            return stage
    return "other"


def group_tags(feature_names: List[str], plant: str,
               overrides: Optional[Dict[str, str]] = None) -> "OrderedDict[str, List[str]]":
    """OrderedDict stage → [tags], in diagram order. Unmatched tags go to 'other'."""
    topo = TOPOLOGIES[plant.lower()]
    groups: "OrderedDict[str, List[str]]" = OrderedDict((k, []) for k in topo.stage_keys())
    groups["other"] = []
    overrides = overrides or {}
    for t in feature_names:
        s = overrides.get(t, stage_of(t, plant))
        groups.setdefault(s, []).append(t)
    if not groups["other"]:
        groups.pop("other")
    return groups


# ── tag → physical type ───────────────────────────────────────────────────────

_TYPE_RULES = [
    (re.compile(r"(^LIT|_LT_|_LS_)"), "level"),
    (re.compile(r"(^FIT|_FIT_|_FQ_|_FIC_)"), "flow"),
    (re.compile(r"(^PIT|^DPIT|_PIT_|_DPIT_|_PIC_)"), "pressure"),
    (re.compile(r"(^AIT|_AIT_|_AT_)"), "quality"),
    (re.compile(r"(^MV|_MV_|_MCV_|_SV_)"), "valve"),
    (re.compile(r"(^P\d|_P_|^UV)"), "pump"),
]


def component_type(tag: str) -> str:
    for rx, t in _TYPE_RULES:
        if rx.search(tag):
            return t
    return "other"


def is_actuator(tag: str) -> bool:
    return component_type(tag) in ("valve", "pump")


def is_sensor(tag: str) -> bool:
    return not is_actuator(tag)

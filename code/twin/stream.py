"""stream.py - readings -> score -> alarms with their confidence -> explanation.

    s = Stream("swat", scales="twin")      readings of the twin; scales="plant": recorded readings of the plant
    s.push(X)                              the next seconds, any number of rows; nothing that was scored before changes
    s.alarms(name)                         every alarm with one threshold (s.names; the first one decides)
    s.explain(row, name)                   the four levels at one second
    s.attack(change, name)                 was this simulated attack (attacks.Change) found?
"""
import csv
import os
from dataclasses import dataclass, field

import numpy as np

from . import xai
from .confidence import PAUSE, Confidence
from .detector import FROZEN, Detector

STATE_EVERY = 600                                                              # seconds between two saved states of the detector


def stages_of(plant):
    """The sub-stage of every feature."""
    with open(os.path.join(FROZEN, plant, "features.csv"), encoding="utf-8", newline="") as f:
        return [r["stage"] for r in csv.DictReader(f)]


@dataclass
class Alarm:
    """c: the confidence c_t second by second.  Rows count from the start of the stream."""
    start: int
    c: np.ndarray = field(repr=False)
    feature: str                                                               # first in the list at the first second
    stage: str
    limit: float
    running: bool                                                              # may still go on: a pause of up to 30 s does not end it

    @property
    def end(self):
        return self.start + len(self.c) - 1

    @property
    def highest(self):
        return float(self.c[-1])

    @property
    def raised(self):
        """False: only the analyst sees it."""
        return self.highest >= self.limit


class Stream:
    def __init__(self, plant, scales="twin"):
        self.plant, self.d, self.spare = plant, Detector(plant, scales), Detector(plant, scales)      # the spare one is for second runs
        self.confidence, self.stages, self.names = Confidence(plant, scales), stages_of(plant), list(self.d.thresholds)
        F = len(self.d.features)
        self.X, self.E, self.r, self.states = np.empty((0, F), np.float32), np.empty((0, F), np.float32), None, {}
        self.first, self.shown, self.made = np.empty(0, int), np.empty(0, int), {}

    @property
    def n(self):
        return len(self.X)

    def push(self, X):
        a = self.n
        if not len(X):
            return
        if not self.states or a - max(self.states) >= STATE_EVERY:
            self.states[a] = self.d.state()
        X, E, r = self.d.score(X)
        self.X, self.E, m = np.concatenate([self.X, X]), np.concatenate([self.E, E]), len(r["index"])
        r["index"] = r["index"] + a
        self.r = r if self.r is None else joined(self.r, r)
        if m:
            s = xai.Split(self.d, self.r, slice(len(self.r["index"]) - m, None), self.E, np.arange(self.n))
            self.first, self.shown = np.r_[self.first, self.confidence.first(s)], np.r_[self.shown, xai.LISTS["share"](s).argmax(1)]
        self.made = {}

    def place(self, row):
        """Number of the scored second in this row."""
        i = int(np.searchsorted(self.r["index"], row))
        if i == len(self.r["index"]) or self.r["index"][i] != row:
            raise ValueError(f"second {row} is not scored")
        return i

    def alarms(self, name):
        if self.r is None or not len(self.r["index"]):
            return []
        if name not in self.made:
            self.made[name] = []
            for start, c in self.confidence.alarms(self.r, name, self.first):
                j = int(self.shown[self.place(start)])
                self.made[name].append(Alarm(start, c, self.d.features[j], self.stages[j], self.confidence.limit, self.n - start - len(c) < PAUSE))
        return self.made[name]

    def peak(self, name, a, b):
        """(row, score / threshold) where it is highest in the rows [a, b): the second to explain if there is no alarm."""
        i, k = np.searchsorted(self.r["index"], [a, b])
        if i == k:
            raise ValueError("no scored second in this time")
        q = self.r["score"][i:k] / self.r["thresholds"][name][i:k]
        return int(self.r["index"][i + q.argmax()]), float(q.max())

    def before(self, row):
        """The last row not after `row` at which the state of the detector was saved."""
        return max(k for k in self.states if k <= max(row, 0))

    def explain(self, row, name):
        i, d = self.place(row), self.d
        split, again, cut = xai.Split(d, self.r, slice(i, i + 1), self.E, np.arange(self.n)), None, self.before(row - xai.BACK + 1)
        if d.predicted:
            again = xai.Rerun(self.spare, self.states[cut], self.X[cut:row + 1], self.E[cut:row + 1])
        return dict(score=float(self.r["score"][i]), threshold=float(self.r["thresholds"][name][i]), alarm=bool(self.r["alarms"][name][i]),
                    feature=xai.feature_level(d, split, self.X[row], self.E[row], self.stages), dependency=xai.dependency_level(d, self.r, i, again),
                    fusion=xai.fusion_level(d, self.r, i, name), time=xai.time_level(self.r, i, name))

    # ── simulated attacks ──

    def without(self, change, name):
        """Is there an alarm in the same seconds without this attack?"""
        cut, d = self.before(change.start), self.spare
        d.restore(self.states[cut])
        if cut < change.start:
            d.score(self.X[cut:change.start], errors=self.E[cut:change.start])
        return bool(d.score(change.without)[2]["alarms"][name].any())

    def attack(self, change, name):
        """The alarm that found this attack, with its delay and confidence; None: not found.  Found: a new alarm starts between the start of the attack
        and 60 s after its end, and the same seconds without the attack have none."""
        a, b = change.start, min(change.until, self.n)
        on = np.zeros(self.n + 1, bool)                                        # on[k + 1]: row k
        on[self.r["index"] + 1] = self.r["alarms"][name]
        begins = a + np.flatnonzero(on[a + 1:b + 1] & ~on[a:b])
        if change.what == "nothing" or not len(begins) or self.without(change, name):
            return None
        t0, c = int(begins[0]), np.zeros(self.n)
        for x in self.alarms(name):
            c[x.start:x.end + 1] = x.c
        rows, j = t0 + np.flatnonzero(on[t0 + 1:b + 1]), int(self.shown[self.place(t0)])             # later alarms of the same attack count as well
        highest = float(c[rows].max())
        return dict(start=t0, delay=t0 - a, confidence=highest, raised=highest >= self.confidence.limit, feature=self.d.features[j], stage=self.stages[j])


def joined(a, b):
    """Two outputs of Detector.score() that follow each other, as one."""
    return {k: None if v is None else {q: np.concatenate([x, b[k][q]]) for q, x in v.items()} if isinstance(v, dict) else np.concatenate([v, b[k]]) for k, v in a.items()}

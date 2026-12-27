"""confidence.py - the confidence c_t of an alarm: the share of the false alarms of normal operation that never got this far.

    SWaT   the mean of agreement and steadiness
    WADI   steadiness

c_t is one number per second of an alarm, from its own past seconds only, and can only rise.  From 0.7 on the alarm is raised; below, only
the analyst sees it.  Seconds over the threshold belong to one alarm if no pause between them is longer than 30 s.
"""
import numpy as np

from .detector import read_json
from .xai import LISTS

PAUSE = 30                                                                     # seconds below the threshold that do not end an alarm
BACK = 30                                                                      # length of the running mean, seconds


def alarms(over):
    """(first, last) second of every alarm; `over`: True for the seconds over the threshold."""
    i = np.flatnonzero(over)
    if not len(i):
        return np.empty((0, 2), int)
    cut = np.flatnonzero(np.diff(i) > PAUSE + 1)
    return np.c_[np.r_[i[0], i[cut + 1]], np.r_[i[cut], i[-1]]]


# ── how far an alarm has got ──────────────────────────────────────────────────
# over: over the threshold (False in a pause); terms: (score terms, seconds) / threshold; first: number of the first feature in the list

def agreement(over, terms, first):
    """Is a second score term unusual as well?  Highest 30 s mean of the second largest term; a term that says nothing counts as usual (0)."""
    v = np.sort(np.nan_to_num(terms, nan=0.0), 0)[-2]
    s, n, t = np.r_[0.0, np.cumsum(np.where(over, v, 0.0))], np.r_[0, np.cumsum(over)], np.arange(1, len(over) + 1)
    a = np.maximum(t - BACK, 0)
    return np.maximum.accumulate((s[t] - s[a]) / np.maximum(n[t] - n[a], 1))


def steadiness(over, terms, first):
    """Seconds in alarm with the same first feature."""
    k = np.unique(first, return_inverse=True)[1].reshape(-1)
    return np.cumsum((k[:, None] == np.arange(k.max() + 1)) & over[:, None], 0).max(1).astype(float)


VALUES = dict(agreement=agreement, steadiness=steadiness)


# ── c_t ───────────────────────────────────────────────────────────────────────

def lower(highest, v):
    """How many false alarms never got as far as v."""
    return np.searchsorted(np.sort(np.asarray(highest, float)), v, side="left")


class Confidence:
    def __init__(self, plant, scales="plant"):
        c = read_json(plant, "confidence.json")
        self.limit, self.values, self.list = c["raised_from"], c["values"], LISTS[c["first_feature"]]
        self.highest = c["highest"][scales]                                    # {threshold: {value: the highest it reached in every normal false alarm}}

    def first(self, split):
        """Number of the feature whose steadiness counts, for every second."""
        return self.list(split).argmax(1)

    def rank(self, name, v):
        """{value: numbers} -> c_t with one threshold.  Two values: the mean of their places is ranked once more."""
        H = self.highest[name]
        n = len(H[self.values[0]]) + 1
        if len(self.values) == 1:
            return lower(H[self.values[0]], v[self.values[0]]) / n
        place = lambda u: np.mean([lower(H[k], np.asarray(u[k], float)) for k in self.values], 0)    # noqa: E731
        return lower(place(H), place(v)) / n

    def alarms(self, r, name, first):
        """[(first second, c_t second by second)] of every alarm with one threshold.  r: output of Detector.score(); first: see above."""
        rows, out = r["index"], []
        over = np.zeros(int(rows[-1]) + 1, bool)
        over[rows] = r["alarms"][name]
        for a, b in alarms(over):
            k = slice(*np.searchsorted(rows, [a, b + 1]))
            limit = r["thresholds"][name][k]
            if len(limit) != b + 1 - a:
                raise ValueError(f"unscored seconds inside the alarm that starts at {a}")
            terms = np.array([v[k] for v in r["terms"].values()]) / limit
            out.append((int(a), self.rank(name, {v: VALUES[v](r["alarms"][name][k], terms, first[k]) for v in self.values})))
        return out

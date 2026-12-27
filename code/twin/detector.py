"""detector.py - the detector of a plant: score terms, fusion, thresholds.  Nothing is trained here; no label and no later second is used.

    d = Detector("swat")                     scales and thresholds from normal data of the plant: for recorded readings
    d = Detector("swat", scales="twin")      from normal data of the twin: only for readings of the twin
    X, E, r = d.score(readings)              the next seconds, one row per second, in plant units; it goes on where the last call stopped

The temporal model needs its weights in frozen/<plant>/network.pt; they are not part of this repository (TRAINING.md).

X: the readings without gaps (a missing one keeps its last value); E: error of the temporal model per feature, in standard deviations.
r has one entry per scored second (the first 59 s of a recording are not scored):
    index                    row of the readings
    score                    the fused score
    terms {letter: value}    T temporal, P physics rules, D prediction from all others (SWaT), L consumer loops (WADI); nan: nothing to say
    adds {letter: value}     what a term adds to the score; together they are the score
    thresholds, alarms       {name: value}; SWaT "median"; WADI "percentile" (rolling, decides) and "fixed"
    rules, predictions       the value of every rule and loop, and the error of every predicted feature (SWaT)

A class keeps what it must remember in `s`, a dict of numbers and arrays; state() and restore() copy all of it.
"""
import json
import os

import numpy as np

FROZEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frozen")
WARM = 60                                                                      # the first scored second of a recording is its 60th
BATCH = 64                                                                     # windows per pass of the temporal model
AGE_EDGES, AGE_CAP = (0, 1, 2, 3, 5, 10, 30, 60), 10 ** 6                      # seconds since a valve or pump changed
CLOSED, OPEN, OPENING, CLOSING, MOVING = 0, 1, 2, 3, 4
NAN = float("nan")


def weights_file(plant):
    return os.path.join(FROZEN, plant, "network.pt")


def has_weights(plant):
    return os.path.exists(weights_file(plant))


def read_json(plant, name):
    with open(os.path.join(FROZEN, plant, name), encoding="utf-8") as f:
        return json.load(f)


def is_code(c, v):
    return abs(c - v) <= 1e-8 + 1e-5 * v


def age_bin(age):
    return sum(age >= e for e in AGE_EDGES) - 1


# ── T: the temporal model and its score ───────────────────────────────────────

class Temporal:
    """Window -> error of its last second, in standard deviations.  The first windows of a recording repeat its first second."""

    def __init__(self, plant, c, features):
        self.plant, self.c, self.features, self.net = plant, c, features, None
        self.mean, self.scale = np.asarray(c["mean"]), np.asarray(c["scale"])
        self.s = dict(window=np.zeros((c["window"], features), np.float32))

    def load(self):
        import torch

        from .model import TemporalModel
        if not has_weights(self.plant):
            raise FileNotFoundError(f"{weights_file(self.plant)} is missing: the weights are not part of this repository, see TRAINING.md")
        c = self.c
        self.net = TemporalModel(c["encoder"], self.plant, self.features, c["width"], c["heads"], c["layers"], c["dropout"])
        self.net.load_state_dict(torch.load(weights_file(self.plant), map_location="cpu", weights_only=True))
        self.net.eval()

    def standard(self, x):
        z = ((x - self.mean).astype(np.float32) / self.scale).astype(np.float32)
        return np.clip(z, -self.c["limit"], self.c["limit"])

    def move(self, X, first):
        """Moves the window over the rows of X.  (standardised rows with the old window before them, rows of every window)"""
        w = self.s["window"]
        L = len(w)
        Z, at = np.r_[w, self.standard(X)], np.arange(len(X)) + L
        begin = np.maximum.accumulate(np.where(first, at, 0))                  # a window never reaches behind the start of its recording
        rows = np.maximum(at[:, None] + np.arange(1 - L, 1), begin[:, None])
        w[:] = Z[rows[-1]]
        return Z, rows

    def errors(self, X, first):
        import torch
        if self.net is None:
            self.load()
        (Z, rows), out = self.move(X, first), np.empty(X.shape, np.float32)
        with torch.no_grad():
            for a in range(0, len(X), BATCH):
                b = torch.from_numpy(Z[rows[a:a + BATCH]])
                out[a:a + BATCH] = (self.net(b)[:, -1] - b[:, -1]).numpy()
        return out


class MeanScore:
    """SWaT: mean over all features of the squared error, each error at most 3 standard deviations."""

    def __init__(self, c):
        self.s = {}

    def step(self, e, new):
        return float((np.minimum(np.abs(e.astype(np.float64)), 3.0) ** 2).mean())


class LargestFeature:
    """WADI: 10 s means of the error, scaled per feature; the largest one counts, and is read in the 10 s that follow."""

    def __init__(self, c):
        self.unit, self.median, self.spread = (np.asarray(c[k]) for k in ("unit", "median", "spread"))
        self.s = dict(sum=np.zeros(len(self.unit)), n=0, value=NAN)

    def step(self, e, new):
        s = self.s
        if new:
            s["n"], s["value"] = 0, NAN
        if s["n"] == 0:
            s["sum"][:] = 0
        now = s["value"]
        s["sum"] += np.abs(e)
        s["n"] += 1
        if s["n"] == 10:
            m = (s["sum"] / 10).astype(np.float32) * self.unit
            s["n"], s["value"] = 0, float(((m - self.median) / self.spread).max())
        return now


# ── P and L: physics rules and consumer loops ─────────────────────────────────

class Actuators:
    """The joint state of some valves and pump groups, how long it has lasted, and the time since everything was known."""

    def __init__(self, groups):
        self.groups = [(g["kind"], g["columns"]) for g in groups]
        n = len(groups)
        self.s = dict(known=np.full(n, -1), stable=np.full(n, -1), all_known=-1, code=-1, age=AGE_CAP, changed=0, pos=-1)

    def one(self, i, x, new):
        """(known, state) of one valve or pump group."""
        s, (kind, cols) = self.s, self.groups[i]
        c = [float(x[j]) for j in cols]
        if kind == "pump":
            on, off = any(is_code(v, 2.0) for v in c), all(is_code(v, 1.0) for v in c)
            return on or off, 1 if on else 0 if off else -1
        c = c[0]
        shut, open_, moving = is_code(c, 1.0), is_code(c, 2.0), is_code(c, 0.0)
        known = shut or open_ or moving
        if new or known != s["known"][i]:
            s["stable"][i] = -1
        s["known"][i] = known
        if not known:
            return False, -1
        if moving:
            return True, {CLOSED: OPENING, OPEN: CLOSING}.get(int(s["stable"][i]), MOVING)
        s["stable"][i] = CLOSED if shut else OPEN
        return True, CLOSED if shut else OPEN

    def step(self, x, new):
        """(known, state, seconds in this state, seconds since all were known)."""
        s, known, code = self.s, True, 0
        for i in range(len(self.groups)):
            k, m = self.one(i, x, new)
            known, code = known and k, code + max(m, 0) * 5 ** i
        code = code if known else -1
        if new or known != s["all_known"]:
            s["age"], s["changed"], s["pos"] = AGE_CAP, 0, 0
        else:
            s["pos"] += 1
            if code != s["code"]:
                s["age"], s["changed"] = 0, 1
            elif s["changed"]:
                s["age"] += 1
        s["all_known"], s["code"] = int(known), code
        return known, code, s["age"], s["pos"]


class Rule:
    """value(x, new, pos) is the size of the rule's error, nan where it says nothing; `last` is its latest value on the scale of the score."""

    def __init__(self, c):
        self.c, self.act, self.s, self.last = c, Actuators(c["actuators"]), {}, NAN

    def step(self, x, new, pos):
        self.last = (self.value(x, new, pos) - self.c["median"]) / self.c["scale"]
        return self.last

    def group(self, code, age):
        """(centre, spread) of the normal error in this state."""
        t = self.c["table"]
        return t.get(f"{code},{age_bin(age)}") or t.get(f"{code},-1")

    def columns(self):
        """The features the rule reads."""
        c = self.c
        return np.unique([j for a in c["actuators"] for j in a["columns"]] + [c[k] for k in ("level", "flow", "set_point") if k in c] + list(c.get("flows", [])))


class ValveFollowsLevel(Rule):
    """The valve must be open below one tank level and closed above another; value: seconds of disagreement beyond the tolerance."""

    def __init__(self, c):
        super().__init__(c)
        self.s = dict(length=0)

    def value(self, x, new, pos):
        known, code, _, since = self.act.step(x, new)
        level, on = float(x[self.c["level"]]), code in (OPEN, OPENING)
        off, must_on, must_off = code in (CLOSED, CLOSING), level < self.c["open_below"], level > self.c["closed_above"]
        wrong = known and ((off and must_on and not must_off) or (on and must_off and not must_on))
        self.s["length"] = (self.s["length"] if since > 0 else 0) + 1 if wrong else 0
        return float(max(self.s["length"] - self.c["tolerance_s"], 0)) if known and since >= WARM - 1 else NAN


class FlowMatchesValve(Rule):
    """The measured flow against the normal flow of the valve state."""

    def __init__(self, c):
        super().__init__(c)
        self.s = dict(pos=-1, usable=-1)

    def value(self, x, new, pos):
        _, code, age, since = self.act.step(x, new)
        q = self.c["flow_per_state"][code] if code >= 0 else None
        usable = q is not None
        self.s["pos"] = 0 if since == 0 or usable != self.s["usable"] else self.s["pos"] + 1
        self.s["usable"] = int(usable)
        g = self.group(code, age) if usable and self.s["pos"] >= WARM - 1 else None
        return abs((float(x[self.c["flow"]]) - q - g[0]) / g[1]) if g else NAN


class TankBalance(Rule):
    """The level change over h seconds against inflow minus outflow over the same time, `lag` seconds earlier."""

    def __init__(self, c):
        super().__init__(c)
        self.h, self.lag = c["h"], c["lag"]
        self.s = dict(rows=np.zeros((self.h + self.lag + 1, 1 + len(c["flows"]))))

    def value(self, x, new, pos):
        known, code, age, _ = self.act.step(x, new)
        R = self.s["rows"]
        R[:-1] = R[1:]
        R[-1] = x[[self.c["level"], *self.c["flows"]]]
        if not known or pos < max(self.h + self.lag, WARM - 1):
            return NAN
        n = len(R)
        sums = R[n - self.lag - self.h:n - self.lag, 1:].sum(0)
        e = R[-1, 0] - R[-1 - self.h, 0] - (float(sums @ self.c["weights"]) + self.c["constant"])
        g = self.group(code, age)
        return abs((e - g[0]) / g[1]) if g else NAN


class FollowsSetPoint(Rule):
    """A consumer loop: the controller's flow against its set point, a straight line per valve state."""

    def value(self, x, new, pos):
        known, code, age, since = self.act.step(x, new)
        line, g = self.c["line_per_state"].get(str(code)), self.group(code, age)
        if not known or since < WARM - 1 or line is None or g is None:
            return NAN
        e = float(x[self.c["flow"]]) - (float(x[self.c["set_point"]]) * line[0] + line[1])
        S = self.c["scales"]
        return abs(e - g[0]) / S.get(f"{code},{age_bin(age)}", S["all"])


RULES = dict(valve_follows_level=ValveFollowsLevel, flow_matches_valve=FlowMatchesValve, tank_balance=TankBalance, follows_set_point=FollowsSetPoint)


class Rules:
    """Some rules as one term: the largest value of those that say something."""

    def __init__(self, configs):
        self.rules = [RULES[c["type"]](c) for c in configs]

    def step(self, x, new, pos):
        v = [r.step(x, new, pos) for r in self.rules]
        v = [a for a in v if a == a]
        return max(v) if v else NAN

    def states(self):
        return {f"{i}{n}": s for i, r in enumerate(self.rules) for n, s in (("", r.s), ("a", r.act.s))}


# ── D: prediction from all others ─────────────────────────────────────────────

class Prediction:
    """SWaT: the mean error of predicting a feature from all others, now and 10, 30 and 60 s ago.  `errors` holds the latest error of every
    predicted feature on its normal scale (nan: says nothing)."""

    def __init__(self, file):
        with np.load(file) as z:
            self.p = {k: z[k] for k in z.files}
        p, n = self.p, len(self.p["mu"])
        self.lags, self.cap, self.errors = [int(v) for v in p["lags"]], np.log1p(float(p["age_max"])), np.full(len(p["median"]), NAN)
        self.s = dict(z=np.zeros((max(self.lags) + 1, n), np.float32), code=np.full((max(self.lags) + 1, len(p["state_sensor"])), -1),
                      last=np.zeros(len(p["state_sensor"]), np.float32), age=np.zeros(len(p["state_sensor"]), np.int64))

    def step(self, x, new, pos):
        p, s = self.p, self.s
        x = np.clip(x, p["low"], p["high"])
        v = x[p["state_sensor"]]
        s["age"][:] = np.where((v != s["last"]) | new, 0, s["age"] + 1)
        s["last"][:] = v
        hit = p["state_value"] == v[:, None]                                   # (valves and pumps, values)
        for k in ("z", "code"):
            s[k][1:] = s[k][:-1]
        s["z"][0] = np.nan_to_num((x.astype(np.float64) - p["mu"]) / p["sd"])
        s["code"][0] = np.where(hit.any(1), hit.argmax(1), -1)
        self.errors = np.full(len(p["median"]), NAN)
        if pos < max(self.lags):
            return NAN
        phi, unknown = np.zeros(int(p["n_columns"]), np.float32), np.zeros(len(v), bool)
        for q, lag in enumerate(self.lags):
            phi[p["value_column"][q]] = s["z"][lag][p["value_sensor"]]
            code = s["code"][lag]
            phi[(p["state_column"][q] + code)[code >= 0]] = 1.0
            unknown |= code < 0
        phi[p["age_column"]] = np.log1p(np.minimum(s["age"], int(p["age_max"]))) / self.cap
        y = phi @ p["weights"] + p["constants"]
        k = len(p["now"])                                                      # first the continuous features, then the states
        e = np.zeros(len(p["median"]), np.float32)
        e[:k] = np.abs(phi[p["now"]] - np.where(p["is_level"], phi[p["before"]], 0) - y[:k])
        L = np.where(p["state_output"] >= 0, y[p["state_output"]], -np.inf)
        w = np.exp(L - L.max(1, keepdims=True))
        own = np.maximum(s["code"][0][p["state_target"]], 0)
        e[k:] = 1.0 - w[np.arange(len(own)), own] / w.sum(1)
        silent = (p["reads_state"] & unknown).any(1)
        self.errors = np.where(silent, NAN, (e - p["median"]) / p["scale"])
        return (float(np.mean(self.errors[~silent])) - float(p["all_median"])) / float(p["all_scale"]) if not silent.all() else NAN

    def states(self):
        return {"": self.s}


# ── thresholds ────────────────────────────────────────────────────────────────

class Fixed:
    def __init__(self, c, history):
        self.c, self.s = c, {}

    def step(self, x, first):
        return self.c["start"]


class Rolling:
    """The last `window` scores and which of them count; the threshold is made again every `every` seconds, within 1/bound to bound x start."""

    def __init__(self, c, history):
        self.c, w = c, c["window"]
        h = history[-w:]
        self.s = dict(values=np.r_[h, np.zeros(w - len(h))], ok=np.r_[np.ones(len(h), bool), np.zeros(w - len(h), bool)], next=len(h) % w, rows=0, limit=c["start"], **self.more)

    def step(self, x, first):
        s, c = self.s, self.c
        if s["rows"] % c["every"] == 0:
            v = s["values"][s["ok"]]
            if len(v) >= c["least_rows"]:
                s["limit"] = min(max(self.make(v), c["start"] / c["bound"]), c["start"] * c["bound"])
        i = s["next"]
        s["values"][i], s["ok"][i] = x, self.counts(x, x > s["limit"], first)
        s["next"], s["rows"] = (i + 1) % c["window"], s["rows"] + 1
        return s["limit"]


class RollingMedian(Rolling):
    """Median + k x MAD.  Seconds in alarm and suspicious seconds never count."""
    more = dict(centre=NAN, spread=NAN)

    def make(self, v):
        s = self.s
        s["centre"] = float(np.median(v))
        d = 1.4826 * float(np.median(np.abs(v - s["centre"])))
        s["spread"] = max(d if d > 0 else float(np.std(v)), 1e-12)
        return s["centre"] + self.c["k"] * s["spread"]

    def counts(self, x, alarm, first):
        return not alarm and not (x - self.s["centre"]) / self.s["spread"] > self.c["k_suspicious"]


class RollingPercentile(Rolling):
    """A high percentile.  Seconds in alarm do not count; they do once the alarm has ended, if it was no longer than `longest`."""
    more = dict(alarm_rows=0)

    def make(self, v):
        return float(np.percentile(v, 100.0 * (1.0 - self.c["level"])))

    def counts(self, x, alarm, first):
        s = self.s
        if s["alarm_rows"] and (not alarm or first):
            if s["alarm_rows"] <= self.c["longest"]:
                s["ok"][(s["next"] - 1 - np.arange(s["alarm_rows"])) % self.c["window"]] = True
            s["alarm_rows"] = 0
        s["alarm_rows"] += bool(alarm)
        return not alarm


THRESHOLDS = dict(median=RollingMedian, percentile=RollingPercentile, fixed=Fixed)


# ── fusion ────────────────────────────────────────────────────────────────────

def fuse(terms, fusion):
    """The score from the terms that say something.  SWaT: mean; WADI: largest."""
    v = [a for a in terms.values() if a == a]
    return 0.0 if not v else sum(v) / len(v) if fusion == "mean" else max(v)


def shares(terms, fusion):
    """What every term adds to the score."""
    v = {k: a for k, a in terms.items() if a == a}
    if fusion == "mean":
        return {k: v[k] / len(v) if k in v else 0.0 for k in terms}
    top = max(v, key=v.get) if v else None
    return {k: v[k] if k == top else 0.0 for k in terms}


# ── the detector ──────────────────────────────────────────────────────────────

class Detector:
    def __init__(self, plant, scales="plant"):
        if scales not in ("plant", "twin"):
            raise ValueError(f"scales must be 'plant' or 'twin', not {scales!r}")
        c, own = read_json(plant, "config.json"), read_json(plant, f"scales_{scales}.json")
        self.plant, self.features, self.fusion, self.start = plant, c["features"], c["fusion"], np.asarray(c["start_values"], np.float32)
        self.temporal = Temporal(plant, c["network"], len(self.features))
        self.kind = (MeanScore if c["score"] == "mean" else LargestFeature)(own["score"])
        self.t = own["temporal"]                                               # median and scale of T
        self.terms = {k: Rules([{**r, **own["rules"].get(r["name"], {})} for r in v]) for k, v in c["rules"].items()}
        self.rules = [r for e in self.terms.values() for r in e.rules]
        self.predicted = []
        if c["prediction"]:
            D = self.terms["D"] = Prediction(os.path.join(FROZEN, plant, c["prediction"]))
            D.p.update({k: np.asarray(v) for k, v in own["prediction"].items()})
            self.predicted = [self.features[i] for i in D.p["target_sensor"]]
        history = np.load(os.path.join(FROZEN, plant, f"history_{scales}.npy"))                      # the scores of normal data that a rolling threshold starts from
        self.thresholds = {n: THRESHOLDS[n](v, history) for n, v in own["thresholds"].items()}
        self.s = dict(last=self.start.copy(), pos=-1)

    def evidence(self, reading, new=False):
        """One second for all terms but T: (reading without gaps, first second of a recording?, {letter: value})."""
        s, x = self.s, np.asarray(reading, np.float32)
        if x.shape != s["last"].shape:
            raise ValueError(f"{x.shape} readings instead of {s['last'].shape}")
        new = bool(new) or s["pos"] < 0
        x = np.where(np.isnan(x), s["last"], x)
        s["last"][:], s["pos"] = x, 0 if new else s["pos"] + 1
        return x, new, {k: e.step(x, new, s["pos"]) for k, e in self.terms.items()}

    def score(self, readings, new=None, errors=None):
        """(X, E, r), see the top.  new: True where a recording starts; errors: E, if it is known already."""
        X = np.array(readings, np.float32)
        n, first, pos = len(X), np.empty(len(X), bool), np.empty(len(X), np.int64)
        V, Z = {k: np.empty(n) for k in self.terms}, np.full((n, len(self.rules)), NAN)
        P = np.full((n, len(self.predicted)), NAN, np.float32) if self.predicted else None
        for i in range(n):
            X[i], first[i], v = self.evidence(X[i], new is not None and new[i])
            pos[i], Z[i] = self.s["pos"], [r.last for r in self.rules]
            for k, a in v.items():
                V[k][i] = a
            if P is not None:
                P[i] = self.terms["D"].errors
        if errors is None:
            E = self.temporal.errors(X, first)
        else:
            E = np.asarray(errors, np.float32)
            self.temporal.move(X, first)
        T = np.array([self.kind.step(E[i], first[i]) for i in range(n)])
        rows, letters, names = np.flatnonzero(pos >= WARM - 1), ["T", *V], list(self.thresholds)
        terms = [{"T": (T[i] - self.t["median"]) / self.t["scale"], **{k: V[k][i] for k in V}} for i in rows]
        score = np.array([fuse(t, self.fusion) for t in terms], float)
        limits = np.array([[self.thresholds[k].step(x, pos[i] == WARM - 1) for k in names] for i, x in zip(rows, score)], float).reshape(-1, len(names))
        adds = [shares(t, self.fusion) for t in terms]
        return X, E, dict(index=rows, score=score, rules=Z[rows], predictions=None if P is None else P[rows],
                          terms={k: np.array([t[k] for t in terms], float) for k in letters}, adds={k: np.array([t[k] for t in adds], float) for k in letters},
                          thresholds={k: limits[:, j] for j, k in enumerate(names)}, alarms={k: score > limits[:, j] for j, k in enumerate(names)})

    # ── stop and go on ──

    def states(self):
        out = {"": self.s, "temporal": self.temporal.s, "score": self.kind.s, **{f"threshold {n}": t.s for n, t in self.thresholds.items()}}
        return {**out, **{f"{k} {n}": s for k, e in self.terms.items() for n, s in e.states().items()}}

    def state(self):
        return {(n, k): np.array(v) for n, s in self.states().items() for k, v in s.items()}

    def restore(self, state):
        for n, s in self.states().items():
            for k in s:
                a = state[n, k]
                s[k] = a.copy() if a.shape else a.item()

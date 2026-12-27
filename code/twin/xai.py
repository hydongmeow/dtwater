"""xai.py - the explanation of one second on four levels.

    feature_level       which features make up the score: the ten largest shares, with measured and expected value
    dependency_level    which rules, loops and predictions are violated (above 1, the highest value in normal data)
    fusion_level        what every score term adds, and whether the alarm would stand without it
    time_level          score, threshold and terms over the last 5 min, and which term rose first

They split the score that is compared with the threshold and use no label and no later second.  They say where to look, not what the cause is.
"""
import numpy as np

BIN = 10                                                                       # WADI: the score reads the mean of the last complete 10 s
BACK = 60                                                                      # a replaced feature is replaced from 60 s before on
BEFORE, LEAST = 300, 0.1                                                       # time level: seconds shown; a rise below a tenth of the threshold does not count


# ── the score, split over the features ────────────────────────────────────────

def last_ten_seconds(E, pos, rows):
    """Mean absolute error of every feature in the last complete 10 s before each row, as the WADI score reads it.  pos: seconds since the
    start of the recording; nan in its first 10 s."""
    c = np.vstack([np.zeros(E.shape[1]), np.cumsum(np.abs(E), 0, dtype=np.float64)])
    end = rows - pos[rows] % BIN
    ok, out = (pos[rows] >= BIN) & (end >= BIN), np.full((len(rows), E.shape[1]), np.nan)
    out[ok] = ((c[end[ok]] - c[end[ok] - BIN]) / BIN).astype(np.float32)
    return out


class Split:
    """One row per second, one column per feature.

    error   the temporal model's error in standard deviations (WADI: mean of the 10 s the score reads)
    by      {score term: values}, on the scale of the score
    share   mean (SWaT): what the features add, the sum is the score; largest (WADI): the largest value of a feature in any term, the largest
            of all is the score"""

    def __init__(self, d, r, k, E, pos):
        """d: the detector; r: output of its score(); k: a slice of the scored seconds; E, pos: errors and seconds since the start of the recording, one
        entry per row."""
        rows, n = r["index"][k], len(d.features)
        lo, hi = max(rows[0] - 2 * BIN, 0), rows[-1] + 1
        E, pos, rows, mean = np.asarray(E[lo:hi]), pos[lo:hi], rows - lo, d.fusion == "mean"
        self.error = np.abs(E[rows]).astype(np.float64) if mean else last_ten_seconds(E, pos, rows)
        self.by, at = {}, 0
        with np.errstate(invalid="ignore"):
            if mean:
                self.by["T"] = (np.minimum(self.error, 3.0) ** 2 - d.t["median"]) / (n * d.t["scale"])
            else:
                s = d.kind
                self.by["T"] = np.nan_to_num(((self.error * s.unit - s.median) / s.spread - d.t["median"]) / d.t["scale"], nan=-np.inf)
        for letter, e in d.terms.items():
            v = np.full((len(rows), n), 0.0 if mean else -np.inf)
            if letter == "D":
                p, z = e.p, r["predictions"][k].astype(np.float64)
                m = np.isfinite(z).sum(1, keepdims=True)
                v[:, p["target_sensor"]] = np.where(np.isfinite(z), (z - float(p["all_median"])) / (np.maximum(m, 1) * float(p["all_scale"])), 0.0)
            else:
                z = np.nan_to_num(r["rules"][k][:, at:at + len(e.rules)], nan=-np.inf)
                at += len(e.rules)
                top, high = z.argmax(1), z.max(1)
                for q, rule in enumerate(e.rules):
                    j = rule.columns()
                    if mean:                                                   # the largest rule counts, shared equally by the features it reads
                        i = np.flatnonzero((top == q) & np.isfinite(high))
                        v[np.ix_(i, j)] = high[i, None] / len(j)
                    else:
                        v[:, j] = np.maximum(v[:, j], z[:, q, None])
            self.by[letter] = v
        if mean:
            speak = np.sum([np.isfinite(r["terms"][t][k]) for t in self.by], 0)[:, None]
            self.by = {t: v / np.maximum(speak, 1) for t, v in self.by.items()}
            self.share = np.sum(list(self.by.values()), 0)
        else:
            self.share = np.max(list(self.by.values()), 0)


LISTS = dict(share=lambda split: split.share, error=lambda split: split.error)                       # share: the list that is shown


# ── the feature behind a failed prediction ────────────────────────────────────

class Rerun:
    """SWaT: the predictions once more, with one feature set to what the temporal model expected of it."""

    def __init__(self, d, state, X, E):
        """state: the detector right before the first row of X (readings) and E (errors); the last row is the second to explain."""
        self.d, self.X, self.lo = d, X, max(len(X) - BACK, 0)
        self.expected = X[self.lo:] + E[self.lo:] * d.temporal.scale.astype(np.float32)
        for j, v in self.codes(d).items():                                     # valves and pumps: the nearest state there is
            v = np.asarray(v, np.float32)
            self.expected[:, j] = v[np.abs(self.expected[:, j, None] - v).argmin(1)]
        d.restore(state)
        for x in X[:self.lo]:
            d.evidence(x)
        self.state = d.state()

    @staticmethod
    def codes(d):
        """{column: allowed values} of the valves and pumps."""
        p = d.terms["D"].p
        out = {int(j): np.unique(v[np.isfinite(v)]) for j, v in zip(p["state_sensor"], p["state_value"])}
        return {**out, **{j: np.array([d.temporal.mean[j]]) for j, f in enumerate(d.features) if j not in out and (f.startswith(("MV", "UV")) or f[0] == "P" and f[1:].isdigit())}}

    def errors(self, j):
        """The error of every prediction without feature j."""
        self.d.restore(self.state)
        for x, e in zip(self.X[self.lo:], self.expected):
            x = x.copy()
            x[j] = e[j]
            self.d.evidence(x)
        return self.d.terms["D"].errors


# ── the four levels ───────────────────────────────────────────────────────────

def feature_level(d, split, X, E, stages, n=10):
    """split: of this second only; X, E: its readings and errors."""
    v, out = LISTS["share"](split)[0], []
    for j in np.argsort(-v, kind="stable")[:n]:
        by = {t: float(a[0, j]) for t, a in split.by.items() if np.isfinite(a[0, j])}
        out.append(dict(feature=d.features[j], stage=stages[j], share=float(v[j]), mainly=max(by, key=by.get), terms=by, measured=float(X[j]), expected=float(X[j] + E[j] * d.temporal.scale[j])))
    return out


def dependency_level(d, r, i, again=None, n=5):
    """The three highest rules and loops and, on SWaT, up to n violated predictions.  again: a Rerun; then every violated prediction also names
    the feature behind it, the one whose replacement lowers its error most."""
    out = [dict(relation=q.c["name"], value=float(v), violated=bool(v > 1), features=[d.features[j] for j in q.columns()]) for v, q in zip(r["rules"][i], d.rules) if np.isfinite(v)]
    out = sorted(out, key=lambda a: -a["value"])[:3]
    if r["predictions"] is None:
        return out
    z = np.nan_to_num(r["predictions"][i].astype(np.float64), nan=-np.inf)
    wrong = [int(k) for k in np.argsort(-z)[:n] if z[k] > 1]
    without = np.array([again.errors(j) for j in range(len(d.features))]) if again is not None and wrong else None
    for k in wrong:
        out.append(dict(relation="predicted from all others", value=float(z[k]), violated=True, features=[d.predicted[k]]))
        if without is not None:
            j = int(np.nanargmin(without[:, k]))
            out[-1].update(behind=d.features[j], value_without=float(without[j, k]))
    return out


def fusion_level(d, r, i, name):
    """One line per score term."""
    v = {k: float(x[i]) for k, x in r["terms"].items() if np.isfinite(x[i])}
    fuse, limit, out = (lambda a: sum(a) / len(a)) if d.fusion == "mean" else max, float(r["thresholds"][name][i]), []
    for k, x in v.items():
        rest = [b for a, b in v.items() if a != k]
        without = fuse(rest) if rest else 0.0
        out.append(dict(term=k, value=x, adds=float(r["adds"][k][i]), score_without=without, alarm_without=without > limit))
    return out


def time_level(r, i, name):
    """A term has risen at the first second at which it has made half of its way from its usual value in these 5 min to its present value."""
    a, limit, rise = max(i - BEFORE, 0), float(r["thresholds"][name][i]), {}
    for k, v in r["terms"].items():
        v = v[a:i + 1]
        if np.isfinite(v[-1]) and np.isfinite(v[:-1]).any():
            low = float(np.nanmedian(v[:-1]))
            if v[-1] - low >= LEAST * limit:
                late = np.flatnonzero(~(v >= low + 0.5 * (v[-1] - low)))        # the last second below half of the way
                rise[k] = (len(v) - 2 - late[-1] if len(late) else len(v) - 1, float(v[-1] - low))
    line = dict(row=r["index"][a:i + 1], score=r["score"][a:i + 1], threshold=r["thresholds"][name][a:i + 1], **{k: v[a:i + 1] for k, v in r["terms"].items()})
    return dict(first=max(rise, key=lambda k: (rise[k][0], rise[k][1])) if rise else None, seconds_before={k: int(v[0]) for k, v in rise.items()}, line=line)

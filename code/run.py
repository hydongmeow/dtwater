"""run.py - the digital twin, an attack on it, the alarms and their explanation, in the terminal.

    python run.py swat                                                     one attack on the twin of SWaT
    python run.py wadi --list                                              all techniques, variants and assets
    python run.py wadi --technique T1692.001 --variant on --assets 2_P_003_STATUS --duration 200
    python run.py swat --campaign 8                                        a random campaign: 9,000 s, eight techniques
    python run.py swat --readings recording.csv                            a recording: one row per second, in plant units, with the
                                                                           columns of frozen/swat/features.csv; missing values may be empty
--save out.csv             score, thresholds, terms, alarms and confidence of every second
--save-readings out.csv    the readings of the twin; attack is 1 while an attack that changes something runs

Detection and explanation need the weights of the temporal model in frozen/<plant>/network.pt, which are not part of this repository
(TRAINING.md).  Without them the attack is simulated only.
"""
import argparse
import csv
import sys

import numpy as np

from twin import attacks
from twin.detector import has_weights
from twin.stream import Stream

TERMS = dict(T="temporal", P="physics rules", D="prediction from all others", L="consumer loops")
CHUNK = 600                                                                    # seconds that are read at once


# ── what is printed ───────────────────────────────────────────────────────────

def show_list(plant):
    tw = attacks.calibrated(plant)
    for v in attacks.VARIANTS:
        print(f"{attacks.title(v.technique)}\n    --technique {v.technique} --variant \"{v.name}\"    {v.does}" + (f"; --value: {v.means}" if v.value else ""))
        for k in v.assets:
            print(f"    {k}: {', '.join(attacks.assets(tw, k))}")


def show_alarms(s, name, most=20):
    A = s.alarms(name)
    print(f"\nthreshold {name}: {len(A)} alarm(s), {sum(a.raised for a in A)} raised")
    for a in A[:most]:
        print(f"    second {a.start} to {a.end}: c_t {a.highest:.2f}, {'raised' if a.raised else 'with the analyst'}; first feature {a.feature} ({a.stage})")
    if len(A) > most:
        print(f"    and {len(A) - most} more (all of them with --save)")


def show_attacks(run, s=None, name=None):
    """s, name: also say whether they were found with this threshold."""
    print("\nattacks" + (f", threshold {name}" if s else ""))
    for c in run.changes:
        what, found = dict(nothing="changes nothing", plant="changes the plant").get(c.what, "changes only reports"), ""
        if s:
            v = s.attack(c, name)
            found = ": not found" if v is None else f": found after {v['delay']} s, c_t {v['confidence']:.2f}, {'raised' if v['raised'] else 'with the analyst'}; first feature {v['feature']} ({v['stage']})"
        print(f"    {attacks.title(c.attack.technique)} on {' + '.join(map(str, c.attack.targets))}, second {c.start} to {c.stop}, {what}{found}")


def show_explanation(s, row, name):
    e = s.explain(row, name)
    print(f"\nexplanation of second {row}, threshold {name}: score {e['score']:.3f}, threshold {e['threshold']:.3f}, {'alarm' if e['alarm'] else 'no alarm'}")
    print("  1. features with the largest shares")
    for f in e["feature"][:5]:
        print(f"    {f['feature']} ({f['stage']}): share {f['share']:.3f}, mainly {TERMS[f['mainly']]}; measured {f['measured']:.4g}, expected {f['expected']:.4g}")
    print("  2. relations (violated above 1)")
    for d in e["dependency"]:
        print(f"    {d['relation']} [{', '.join(d['features'])}]: {d['value']:.2f}, {'violated' if d['violated'] else 'holds'}" + (f"; without {d['behind']}: {d['value_without']:.2f}" if "behind" in d else ""))
    print("  3. score terms")
    for t in e["fusion"]:
        print(f"    {TERMS[t['term']]}: {t['value']:.3f}, adds {t['adds']:.3f}; score without it {t['score_without']:.3f}, {'still an alarm' if t['alarm_without'] else 'no alarm'}")
    first = e["time"]["first"]
    print("  4. time\n    " + (f"{TERMS[first]} rose first, {e['time']['seconds_before'][first]} s before" if first else "no term rose in the last 5 min"))


def save(s, file):
    r = s.r
    with open(file, "w", encoding="utf-8", newline="") as f:
        out, c = csv.writer(f), {k: np.full(s.n, np.nan) for k in s.names}
        for k in s.names:
            for a in s.alarms(k):
                c[k][a.start:a.end + 1] = a.c
        out.writerow(["second", "score", *(f"term_{k}" for k in r["terms"]), *(f"{q}_{k}" for k in s.names for q in ("threshold", "alarm", "confidence"))])
        for i, row in enumerate(r["index"]):
            v = [r["score"][i], *(t[i] for t in r["terms"].values()), *(x for k in s.names for x in (r["thresholds"][k][i], int(r["alarms"][k][i]), c[k][row]))]
            out.writerow([row, *("" if x != x else x if isinstance(x, int) else f"{x:.6g}" for x in v)])
    print(f"\nsaved: {file}")


def save_readings(X, run, file):
    y = np.zeros(len(X), int)
    for c in run.changes:
        if c.what != "nothing":
            y[c.start:c.stop] = 1
    with open(file, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["second", *run.tw.feature_names, "attack"])
        out.writerows([i, *(f"{v:.9g}" for v in x), y[i]] for i, x in enumerate(X))
    print(f"\nsaved: {file}")


# ── the runs ──────────────────────────────────────────────────────────────────

def push(s, X_of, n):
    """X_of(first row, number of rows) -> readings."""
    for a in range(0, n, CHUNK):
        s.push(X_of(a, min(CHUNK, n - a)))
        print(f"\r{min(a + CHUNK, n)} of {n} s", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)


def simulation(o):
    """(the twin with its attacks, seconds to run)."""
    if o.campaign is not None:
        return attacks.campaign(o.plant, o.campaign), attacks.STEPS
    run, v = attacks.Run(attacks.calibrated(o.plant, o.seed)), attacks.variant(o.technique, o.variant)
    targets = o.assets or [attacks.assets(run.tw, k)[0] for k in v.assets]
    c = run.add(attacks.own(run.tw, v, targets, run.tw.t + o.start, o.duration, o.value))
    print(f"{o.plant}: {attacks.title(v.technique)}, {v.does}; on {' + '.join(targets)}, second {c.start} to {c.stop}")
    return run, c.until


def recorded(o):
    import pandas as pd
    s, D = Stream(o.plant, scales="plant"), pd.read_csv(o.readings, skipinitialspace=True)
    missing = [f for f in s.d.features if f not in D.columns]
    if missing:
        sys.exit(f"{o.readings} has no column {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}")
    X = D[s.d.features].to_numpy(np.float32)
    push(s, lambda a, m: X[a:a + m], len(X))
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("plant", choices=("swat", "wadi"))
    p.add_argument("--list", action="store_true", help="show techniques, variants and assets")
    p.add_argument("--technique", default="T0830", help="default T0830")
    p.add_argument("--variant", help="default: the first one of the technique")
    p.add_argument("--assets", nargs="+", help="one per kind that the variant needs; default: the first ones")
    p.add_argument("--start", type=int, default=120, help="second at which the attack starts (default 120)")
    p.add_argument("--duration", type=int, default=200, help="150 to 400 s (default 200)")
    p.add_argument("--value", type=float, help="instead of the usual value of the variant")
    p.add_argument("--seed", type=int, default=0, help="seed of the twin (default 0)")
    p.add_argument("--campaign", type=int, metavar="SEED", help="a random campaign instead of one attack")
    p.add_argument("--readings", metavar="FILE", help="a recording instead of the twin")
    p.add_argument("--save", metavar="FILE", help="write what the detector says to a CSV file")
    p.add_argument("--save-readings", metavar="FILE", help="write the readings of the twin to a CSV file")
    o = p.parse_args()
    if o.list:
        return show_list(o.plant)
    ready, run = has_weights(o.plant), None
    if o.readings:
        if not ready:
            sys.exit(f"frozen/{o.plant}/network.pt is missing: see TRAINING.md")
        s = recorded(o)
    else:
        try:
            run, n = simulation(o)
        except ValueError as e:
            sys.exit(f"{e}.  All attacks: python run.py {o.plant} --list")
        if ready:
            s = Stream(o.plant, scales="twin")
            push(s, lambda a, m: run.advance(m), n)
        X = s.X if ready else run.advance(n)
        if o.save_readings:
            save_readings(X, run, o.save_readings)
        if not ready:
            show_attacks(run)
            return print(f"\nsimulated only: detection and explanation need frozen/{o.plant}/network.pt, see TRAINING.md")
    if s.r is None or not len(s.r["index"]):
        sys.exit("the first 59 s of a recording are not scored: more readings are needed")
    for name in s.names:
        if run:
            show_attacks(run, s, name)
        show_alarms(s, name)
    name = s.names[0]                                                          # the threshold that decides
    A = s.alarms(name)
    show_explanation(s, A[0].start if A else s.peak(name, 0, s.n)[0], name)
    if o.save:
        save(s, o.save)


if __name__ == "__main__":
    main()

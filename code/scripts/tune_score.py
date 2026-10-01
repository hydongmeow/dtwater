"""
scripts/tune_score.py
=====================
Pick the composite weights, the per-channel clip, the threshold percentile and
the alarm dwell — chosen on one set of attack segments, reported on the others.

Why the split is by SEGMENT and not by time
-------------------------------------------
A chronological 50/50 cut of the SWaT attack period puts segment
`226074-261974` — 35,900 points, 65.7 % of ALL attack points, and the single
easiest one (AUROC 0.972 on its own) — entirely on one side.  The tuning half
then reads 5.25 % attack and the reporting half 19.13 %, and pooled AUROC swings
from 0.54 to 0.82 depending purely on which side you look at.  Neither number
means anything on its own.

So: whole segments are dealt alternately into TUNE and REPORT, each carrying the
normal context that precedes it.  No segment is ever cut in half.

Pooled ("micro") AUROC over a heterogeneous attack period is also dominated by
the longest segment, so this script reports THREE numbers:

    micro AUROC        pooled over all points — comparable to published tables,
                       but on SWaT it is essentially one segment's score
    micro ex-largest   the same with the dominant segment removed
    macro AUROC        each segment scored against an equal span of normal
                       either side, then averaged — every incident counts once,
                       which is how an operator experiences it

`z`-normalisation and the threshold percentile always come from the clean
held-out NORMAL set, never from the attack period, exactly as in deployment.
Changing the clip changes the term distributions, so the holdout terms are
re-derived for every clip value rather than reusing a stale calibration.

    python scripts/tune_score.py --run checkpoints/run --plant swat
    python scripts/tune_score.py --run checkpoints/run --plant wadi --split chrono
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch

from baseline_eval import pr_auc, roc_auc                              # noqa: E402
from twin.eval_metrics import all_metrics, sweep_best                  # noqa: E402
from twin.pipeline import load_run                                     # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="checkpoints/run")
ap.add_argument("--plant", default="swat")
ap.add_argument("--split", choices=["segment", "chrono"], default="segment")
ap.add_argument("--select-by", choices=["seg_recall", "f1", "pa_f1", "pak_f1", "macro"],
                default="pak_f1",
                help="what to optimise when picking the operating point. pa_f1 is the "
                     "point-adjusted convention published SWaT/WADI tables use; pak_f1 "
                     "(PA%%20) is the harder variant; f1 is unadjusted.")
ap.add_argument("--max-fpr", type=float, default=0.01, help="holdout false-positive budget")
ap.add_argument("--min-lift", type=float, default=2.0,
                help="reject settings whose precision is not this many times the base rate. "
                     "A stuck alarm scores precision == prevalence (lift 1.0) and near-perfect "
                     "segment recall, which is how the previous sweep selected an 87%%-alarm-rate "
                     "setting on SWaT while its HOLDOUT false-positive rate read 0.54%%.")
ap.add_argument("--max-alarm-rate", type=float, default=0.25,
                help="reject settings that alarm on more than this fraction of the split")
ap.add_argument("--adaptive", action="store_true",
                help="score against a robust trailing baseline instead of a constant threshold")
ap.add_argument("--adapt-block", type=int, default=300)
ap.add_argument("--adapt-blocks", type=int, default=6)
ap.add_argument("--freeze-z", type=float, default=3.0,
                help="with --adaptive: scores above this do not feed the trailing baseline, "
                     "so a sustained attack cannot mask itself (0 = off)")
ap.add_argument("--top", type=int, default=12)
ap.add_argument("--csv", default=None)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()

CLIPS = [None, 2.0, 3.0, 4.0, 6.0]
W_MAE = [0.0, 0.1, 0.3]
# extended past 8.0 because SWaT's winner landed exactly on the old grid edge.
# w_pc is the weight on the physics term relative to a locked mse weight of 1.0,
# so large values approach "physics alone" — which the score autopsy already
# showed to be the single best separator on both plants (AUROC 0.84 / 0.73).
W_PC = [0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 50.0]
QS = [99.0, 99.5, 99.9, 99.95]
DWELLS = [1, 5, 15, 30]

run = load_run(a.run, a.device)
b = run["bundles"][a.plant]
det = b.detector(run["model"], a.device)
pdat = b.pd

print(f"[score] holdout {len(pdat.holdout):,} rows …")
ho = det.score_series(np.asarray(pdat.holdout), mode="all", stride=1)
print(f"[score] test    {len(pdat.test):,} rows …")
te = det.score_series(np.asarray(pdat.test), mode="all", stride=1)
y = np.asarray(pdat.y_test).astype(np.int8)[te["index"]]
n = len(y)


def segments(yy):
    d = np.diff(np.concatenate([[0], yy, [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


SEGS = segments(y)
sizes = np.array([e - s for s, e in SEGS])
big = int(np.argmax(sizes))
print(f"[segments] {len(SEGS)} attack segments, {int(sizes.sum()):,} attack points")
print(f"[segments] largest = {SEGS[big][0]}-{SEGS[big][1]} "
      f"({sizes[big]:,} pts = {sizes[big] / sizes.sum():.1%} of all attack points)")

# ── split: whole segments dealt alternately, each keeping its leading context ──
grp = np.zeros(n, dtype=np.int8)
if a.split == "segment":
    prev = 0
    for i, (s, e) in enumerate(SEGS):
        grp[prev:e] = i % 2
        prev = e
    grp[prev:] = (len(SEGS) - 1) % 2
else:
    grp[n // 2:] = 1
tune, rep = grp == 0, grp == 1
print(f"[split:{a.split}] TUNE {int(tune.sum()):,} pts ({y[tune].mean():.2%} attack, "
      f"{sum(1 for i in range(len(SEGS)) if (i % 2 == 0 or a.split == 'chrono'))} segs)   "
      f"REPORT {int(rep.sum()):,} pts ({y[rep].mean():.2%} attack)\n")


def terms_for(clip, sc):
    if clip is None:
        return (np.asarray(sc["mse"], np.float64), np.asarray(sc["mae"], np.float64),
                np.asarray(sc["pc"], np.float64))
    e = np.clip(np.asarray(sc["resid"], np.float32), -clip, clip)
    return ((e ** 2).mean(1).astype(np.float64), np.abs(e).mean(1).astype(np.float64),
            np.asarray(sc["pc"], np.float64))


def macro_auroc(score, yy, segs, skip=()):
    """each segment vs an equal span of normal either side, averaged."""
    out = []
    for i, (s, e) in enumerate(segs):
        if i in skip:
            continue
        L = e - s
        ctx = np.r_[np.arange(max(0, s - L), s), np.arange(e, min(len(yy), e + L))]
        ctx = ctx[yy[ctx] == 0]
        if len(ctx) < 10:
            continue
        sel = np.r_[np.arange(s, e), ctx]
        lab = np.r_[np.ones(L, np.int8), np.zeros(len(ctx), np.int8)]
        out.append(roc_auc(score[sel], lab))
    return (float(np.mean(out)), float(np.median(out)), len(out)) if out else (np.nan, np.nan, 0)


def drift_normalise(x, block, blocks, lag=1, fallback=(0.0, 1.0), freeze_z=None):
    """(x - trailing median) / (1.4826 * trailing MAD), block-wise. Cancels a slow
    shift in the plant's normal operating point, which a fixed holdout-calibrated
    threshold cannot survive.  `freeze_z` keeps already-anomalous points out of
    the baseline so a long incident cannot mask itself."""
    x = np.asarray(x, np.float64); n = len(x); out = np.empty(n)
    keep = np.ones(n, bool) if freeze_z else None
    for i in range(int(np.ceil(n / block))):
        a_, b_ = i * block, min((i + 1) * block, n)
        hi = max((i - lag) * block, 0); lo = max(hi - blocks * block, 0)
        w = x[lo:hi]
        if keep is not None:
            w = w[keep[lo:hi]]
        if len(w) < max(block, 8):
            m, sd = fallback
        else:
            m = float(np.median(w)); sd = max(float(np.median(np.abs(w - m))) * 1.4826, 1e-9)
        out[a_:b_] = (x[a_:b_] - m) / sd
        if keep is not None:
            keep[a_:b_] = out[a_:b_] <= freeze_z
    return out


def dwell_alarm(exceed, k):
    if k <= 1:
        return exceed
    c = np.concatenate([[0], np.cumsum(exceed.astype(np.int32))])
    out = np.zeros_like(exceed)
    out[k - 1:] = (c[k:] - c[:-k]) >= k
    return out


def seg_recall(alarm, yy):
    segs = segments(yy)
    return (float(np.mean([alarm[s:e].any() for s, e in segs])), len(segs)) if segs else (np.nan, 0)


# ── stage 1: weights + clip ───────────────────────────────────────────────────
rows, cache = [], {}
mask_ex = np.ones(n, bool)
mask_ex[SEGS[big][0]:SEGS[big][1]] = False
for clip in CLIPS:
    mh, ah, ph = terms_for(clip, ho)
    mt, at, pt = terms_for(clip, te)
    mu = {"mse": mh.mean(), "mae": ah.mean(), "pc": ph.mean()}
    sd = {"mse": mh.std() + 1e-9, "mae": ah.std() + 1e-9, "pc": ph.std() + 1e-9}
    zh = {k: (v - mu[k]) / sd[k] for k, v in (("mse", mh), ("mae", ah), ("pc", ph))}
    zt = {k: (v - mu[k]) / sd[k] for k, v in (("mse", mt), ("mae", at), ("pc", pt))}
    for wm in W_MAE:
        for wp in W_PC:
            ct = zt["mse"] + wm * zt["mae"] + wp * zt["pc"]
            ch = zh["mse"] + wm * zh["mae"] + wp * zh["pc"]
            if a.adaptive:
                m0 = float(np.median(ch))
                fb = (m0, max(float(np.median(np.abs(ch - m0))) * 1.4826, 1e-9))
                fz = a.freeze_z or None
                ct = drift_normalise(ct, a.adapt_block, a.adapt_blocks, fallback=fb, freeze_z=fz)
                ch = drift_normalise(ch, a.adapt_block, a.adapt_blocks, fallback=fb, freeze_z=fz)
            key = (clip, wm, wp)
            cache[key] = (ct, ch)
            mac, mac_med, ns = macro_auroc(ct[tune], y[tune], segments(y[tune]))
            rows.append(dict(resid_clip="none" if clip is None else f"{clip:.0f}",
                             w_mae=wm, w_pc=wp,
                             micro=roc_auc(ct[tune], y[tune]),
                             micro_ex=roc_auc(ct[tune & mask_ex], y[tune & mask_ex]),
                             macro=mac, macro_med=mac_med,
                             prauc=pr_auc(ct[tune], y[tune]), key=key))
r1 = pd.DataFrame(rows)
# stage 1 ranks weight/clip candidates, so it always sorts by a RANKING metric even
# when the operating point is later chosen by an F1 variant. .get() with a default so
# adding a --select-by choice can never KeyError here again.
STAGE1_SORT = {"f1": "micro", "macro": "macro", "seg_recall": "macro",
               "pa_f1": "macro", "pak_f1": "macro"}
sort_col = STAGE1_SORT.get(a.select_by, "macro")
r1 = r1.sort_values(sort_col, ascending=False).reset_index(drop=True)

pd.set_option("display.width", 200)
cur = r1[r1.resid_clip.eq("none") & r1.w_mae.eq(0.1) & r1.w_pc.eq(0.1)]
print(f"=== stage 1: ranking quality on TUNE — {a.plant.upper()} "
      f"(chance AUROC 0.500, chance PR-AUC {y[tune].mean():.4f}) ===\n")
show1 = ["resid_clip", "w_mae", "w_pc", "micro", "micro_ex", "macro", "macro_med", "prauc"]
print(r1[show1].head(a.top).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
if len(cur):
    c = cur.iloc[0]
    print(f"\ndeployed today (clip none, w_mae 0.1, w_pc 0.1):  micro {c['micro']:.4f}   "
          f"micro_ex {c['micro_ex']:.4f}   macro {c['macro']:.4f}   PR-AUC {c['prauc']:.4f}")
    bst = r1.iloc[0]
    print(f"best on TUNE (clip {bst['resid_clip']}, w_mae {bst['w_mae']}, w_pc {bst['w_pc']}):  "
          f"micro {bst['micro']:.4f}   micro_ex {bst['micro_ex']:.4f}   macro {bst['macro']:.4f}   "
          f"PR-AUC {bst['prauc']:.4f}")

# ── stage 2: operating point ─────────────────────────────────────────────────
out = []
for _, row in r1.head(5).iterrows():
    ct, ch = cache[row["key"]]
    for q in QS:
        thr = float(np.percentile(ch, q))
        for k in DWELLS:
            fpr = float(dwell_alarm(ch > thr, k).mean())
            for m, name in ((tune, "TUNE"), (rep, "REPORT"), (np.ones(n, bool), "FULL")):
                al = dwell_alarm(ct[m] > thr, k)
                yy = y[m]
                tp = int((al & (yy == 1)).sum())
                p = tp / max(int(al.sum()), 1)
                rc = tp / max(int(yy.sum()), 1)
                base = float(yy.mean())
                nfp = int((al & (yy == 0)).sum())
                mm = all_metrics(al, yy)
                out.append(dict(split=name, resid_clip=row["resid_clip"], w_mae=row["w_mae"],
                                w_pc=row["w_pc"], q=q, dwell=k,
                                f1=mm["f1"], precision=p, recall=rc,
                                pa_f1=mm["pa_f1"], pak_f1=mm["pak_f1"],
                                seg_recall=mm["event_recall"], n_seg=len(segments(yy)),
                                holdout_fpr=fpr, alarm_rate=float(al.mean()),
                                test_fpr=nfp / max(int((yy == 0).sum()), 1),
                                lift=p / max(base, 1e-12)))
r2 = pd.DataFrame(out)

cols = ["resid_clip", "w_mae", "w_pc", "q", "dwell", "pa_f1", "pak_f1", "f1",
        "precision", "lift", "recall", "seg_recall", "alarm_rate", "test_fpr"]
ok = (r2.split.eq("TUNE") & (r2.holdout_fpr <= a.max_fpr)
      & (r2.lift >= a.min_lift) & (r2.alarm_rate <= a.max_alarm_rate))
n_stuck = int((r2.split.eq("TUNE") & (r2.lift < a.min_lift)).sum())
if n_stuck:
    print(f"\n[guard] rejected {n_stuck} setting(s) with precision lift < {a.min_lift} "
          f"(a stuck alarm: precision ~ prevalence, segment recall meaningless)")
t = r2[ok]
key_cols = ["resid_clip", "w_mae", "w_pc", "q", "dwell"]
t = t.sort_values([a.select_by if a.select_by != "macro" else "seg_recall", "precision"],
                  ascending=False).reset_index(drop=True)
print(f"\n=== stage 2: operating points on TUNE within a {a.max_fpr:.1%} holdout FPR budget ===\n")
print(t[cols].head(a.top).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

if len(t):
    best = t.iloc[0]
    m = np.ones(len(r2), bool)
    for c in key_cols:
        m &= r2[c].eq(best[c]).values
    sel = r2[m]
    print(f"\n=== the honest number: settings chosen on TUNE, measured on REPORT ===\n")
    print(sel[["split"] + cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    # ── paper-comparable numbers ─────────────────────────────────────────────
    ct_best, _ = cache[r1[r1.resid_clip.eq(best["resid_clip"]) & r1.w_mae.eq(best["w_mae"])
                          & r1.w_pc.eq(best["w_pc"])].iloc[0]["key"]]
    print("\n=== paper-comparable: best F1 over a threshold sweep, on REPORT ===")
    print("Published SWaT/WADI tables (AnomalyTransformer, USAD, OmniAnomaly, THOC …) report")
    print("point-ADJUSTED F1 with the threshold chosen on the test set. Both conventions")
    print("inflate the number, so this row is the like-for-like comparison — not a")
    print("deployable result. The calibrated-threshold row above is the deployable one.\n")
    swept = []
    for lbl, kk in (("point-wise (no adjustment)", None),
                    ("PA%20   (Kim et al. 2022)", 20.0),
                    ("PA      (k=0)", 0.0)):
        f_r, _ = sweep_best(ct_best[rep], y[rep], k=kk)
        f_f, rate = sweep_best(ct_best, y, k=kk)
        swept.append(dict(convention=lbl, best_f1_REPORT=f_r, best_f1_FULL=f_f, alarm_rate=rate))
    print(pd.DataFrame(swept).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("""
Published plain-F1 on these datasets (Kim et al. 2022, Table 2):
                    SWaT     WADI
    OmniAnomaly     0.782    0.223
    USAD            0.791    0.232
    GDN             0.810    0.570
Compare against the point-wise row and the FULL column — that is like for like.

DO NOT lead with PA on SWaT/WADI. The same paper measured RANDOM scores at
F1_PA = 0.969 (SWaT) and 0.965 (WADI), so a high PA number distinguishes
nothing on these two datasets and reviewers now check for exactly this.""")
    cal_row = sel[sel.split.eq("REPORT")].iloc[0]
    print(f"\nat OUR calibrated threshold (no test-set peeking) on the same split:")
    print(f"    PA F1 {cal_row['pa_f1']:.4f}   PA%20 F1 {cal_row['pak_f1']:.4f}   "
          f"point-wise F1 {cal_row['f1']:.4f}   event recall {cal_row['seg_recall']:.4f}")

    # only the UPPER edge means the search was truncated. w_mae=0, w_pc=0 and dwell=1
    # are natural "off" settings, not evidence that the grid was too small.
    _edges = []
    if float(best["w_pc"]) == max(W_PC):
        _edges.append(f"w_pc={best['w_pc']} is the top of the swept range (max {max(W_PC)})")
    if float(best["w_mae"]) == max(W_MAE):
        _edges.append(f"w_mae={best['w_mae']} is the top of {W_MAE}")
    if float(best["q"]) in (min(QS), max(QS)):
        _edges.append(f"q={best['q']} is at the edge of {min(QS)}–{max(QS)}")
    if int(best["dwell"]) == max(DWELLS):
        _edges.append(f"dwell={int(best['dwell'])} is the top of {DWELLS}")
    if _edges:
        print("\n[boundary] the winner sits on a grid edge, so the true optimum may lie outside "
              "the search:\n    " + "\n    ".join(_edges))

    _clip_arg = ("" if best["resid_clip"] == "none" else f" --resid-clip {best['resid_clip']}")
    print(f"""
deploy exactly this — every value comes from the SAME evaluated row, so do not mix
settings taken from different runs:

  python scripts/apply_scoring.py --run {a.run} --plant {a.plant} \\
      --w-pc {best['w_pc']} --w-mae {best['w_mae']} --q {best['q']} \\
      --dwell {int(best['dwell'])}{_clip_arg}{' --adaptive' if a.adaptive else ''} --write

  (w_pc = {best['w_pc']}   w_mae = {best['w_mae']}   q = {best['q']}
         losses.RESID_CLIP = {best['resid_clip']}   (none = off)
         Detector dwell = {int(best['dwell'])}{'   --adaptive' if a.adaptive else ''})\
{f"   freeze_z = {a.freeze_z}" if a.adaptive and a.freeze_z else ""}

Report all three conventions side by side and say which is which. A PA number
compared against another paper's PA number is fair; a PA number compared against
a point-wise one is not, and reviewers in this area now check.""")
else:
    print(f"\nNO SETTING PASSED. Nothing reached precision lift >= {a.min_lift} within a "
          f"{a.max_fpr:.1%} holdout FPR and {a.max_alarm_rate:.0%} alarm rate.")
    d = r2[r2.split.eq("TUNE")].sort_values("lift", ascending=False)
    print("best available by precision lift (all failing at least one guard):\n")
    print(d[cols].head(6).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nIf the best lift is ~1.0 the score is not separating at a fixed threshold. "
          "Try --adaptive; if that does not help either, the model needs retraining.")

if a.csv:
    r2.to_csv(a.csv, index=False)
    print(f"\n[csv] {a.csv}")

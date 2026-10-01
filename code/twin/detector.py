"""
detector.py
===========
Scores rolling windows with the trained model and turns the three terms into
a composite anomaly score against a threshold calibrated on held-out normal
data (§6).

    Detector.score_series(X_raw, mode="all"|"last")   offline, whole array
    Detector.push(obs)                                 online, one second at a time

Both return the same dict: composite, per-term z-contributions, per-channel
residual and (optionally) per-rule physics violations.

Three scoring options, all off by default so existing checkpoints score exactly
as before:

``resid_clip``   cap every channel's z-residual before averaging.  Without it a
                 single saturated channel owns the score: on SWaT, AIT201 alone
                 is 94 % of the mean squared residual on normal rows (RMS 16.8σ
                 against a Z_CLIP of 20).  Changing it changes the term
                 distributions, so the CALIBRATION must be rebuilt with the same
                 value — ``scripts/apply_scoring.py`` does that.

``adaptive``     score against a robust trailing baseline instead of a constant.
                 The threshold is calibrated on a clean holdout period; if the
                 plant's normal operating point drifts between that period and
                 the moment of use, a fixed threshold is simply in the wrong
                 place.  Measured on SWaT: the holdout-calibrated threshold
                 gives a 0.54 % false-positive rate on the holdout and 87 % on
                 the attack period, with precision *below* prevalence — a stuck
                 alarm.  Dividing by a trailing median/MAD cancels the drift and
                 leaves genuine excursions standing.

``dwell``        require k consecutive exceedances before raising the alarm.
                 Cuts the false-alarm rate at a k-second detection cost.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional

import numpy as np
import torch

from .data import PlantData, windows
from .drift import DriftBaseline
from .losses import DEFAULT_WEIGHTS, NONNEG_TERMS, PhysicsEngine, TERMS, score_terms
from .model import neighbour_deviation_series, reconstruct
from .validation import Calibration




class Detector:
    def __init__(self, model, pd_: PlantData, physics: Optional[PhysicsEngine],
                 calib_all: Calibration, calib_last: Calibration, device="cpu",
                 weights: Optional[Dict[str, float]] = None, method="percentile", q=99.5,
                 resid_clip: Optional[float] = None, adaptive: bool = False,
                 adapt_block: int = 300, adapt_blocks: int = 6, adapt_lag: int = 1,
                 adapt_freeze_z: Optional[float] = 3.0, dwell: int = 1):
        self.model, self.pd, self.physics, self.device = model, pd_, physics, device
        self.calib = {"all": calib_all, "last": calib_last}
        self.win = model.win
        self.weights = {**DEFAULT_WEIGHTS, **(weights or {})}; self.weights["mse"] = 1.0
        self.method, self.q = method, q
        self.resid_clip = resid_clip
        self.adaptive, self.dwell = bool(adaptive), max(int(dwell), 1)
        self.adapt = dict(block=adapt_block, blocks=adapt_blocks, lag=adapt_lag,
                          freeze_z=adapt_freeze_z)
        self.buf: deque = deque(maxlen=self.win)
        self.rule_names = physics.names if physics is not None else []
        self._stream_base: Optional[DriftBaseline] = None
        self._hot = 0

    # ── configuration (UI sliders) ───────────────────────────────────────────
    def set_weights(self, **w):
        self.weights.update({k: float(v) for k, v in w.items() if k in TERMS})
        self.weights["mse"] = 1.0
        return self

    def _baseline(self, mode: str) -> DriftBaseline:
        """A baseline seeded with the calibration's own median/MAD, so the first
        blocks (before history exists) behave exactly like the fixed threshold."""
        c = self.calib[mode].composite(self.calib[mode].holdout_terms, self.weights)
        m = float(np.median(c))
        mad = max(float(np.median(np.abs(c - m))) * 1.4826, 1e-9)
        return DriftBaseline(self.adapt["block"], self.adapt["blocks"], self.adapt["lag"],
                             (m, mad), self.adapt["freeze_z"])

    def threshold(self, mode="last") -> float:
        key = (mode, self.method, self.q, self.adaptive, tuple(sorted(self.weights.items())),
               tuple(sorted(self.adapt.items())))
        hit = getattr(self, "_thr_cache", None)
        if hit is not None and hit[0] == key:               # push() asks every second
            return hit[1]
        cal = self.calib[mode]
        if self.adaptive:
            # calibrate on the holdout composite put through the SAME transform
            c = cal.composite(cal.holdout_terms, self.weights)
            v = float(np.percentile(self._baseline(mode).transform(c), self.q))
        else:
            v = cal.threshold(self.weights, self.method, self.q)
        self._thr_cache = (key, v)
        return v

    def _apply_dwell(self, exceed: np.ndarray) -> np.ndarray:
        if self.dwell <= 1:
            return exceed
        c = np.concatenate([[0], np.cumsum(exceed.astype(np.int32))])
        out = np.zeros_like(exceed)
        out[self.dwell - 1:] = (c[self.dwell:] - c[:-self.dwell]) >= self.dwell
        return out

    # ── offline ──────────────────────────────────────────────────────────────
    @torch.no_grad()
    def score_series(self, X_raw: np.ndarray, mode: str = "all", stride: int = 1,
                     batch: int = 128, with_rules: bool = False) -> Dict[str, np.ndarray]:
        """
        mode="all"  : non-overlapping windows, every point scored (n_points = n//win*win)
        mode="last" : sliding windows (stride), last position scored, aligned to X (NaN before win-1)
        """
        Z = self.pd.z(X_raw)
        cal = self.calib[mode]
        if mode == "all":
            Zw = windows(Z, self.win)
            xh, assdis = reconstruct(self.model, Zw, self.pd.plant, self.device, batch)
            terms = self._terms(xh, Zw, batch, with_rules)
            n = len(Zw) * self.win
            flat = {t: terms[t].reshape(-1) for t in TERMS}
            out = {"index": np.arange(n), "resid": terms["resid"].reshape(n, -1),
                   "assdis": assdis.reshape(-1)}
            if with_rules:
                out["rules"] = terms["pc_rules"].reshape(len(self.rule_names), -1).T
        else:
            Zw = windows(Z, self.win, stride)
            xh, assdis = reconstruct(self.model, Zw, self.pd.plant, self.device, batch)
            terms = self._terms(xh, Zw, batch, with_rules)
            flat = {t: terms[t][:, -1] for t in TERMS}
            out = {"index": np.arange(self.win - 1, len(Z), stride)[:len(Zw)],
                   "resid": terms["resid"][:, -1, :], "assdis": assdis[:, -1]}
            if with_rules:
                out["rules"] = terms["pc_rules"][:, :, -1].T
        out["terms"] = flat
        out.update({t: flat[t] for t in TERMS})
        out["z"] = cal.z(flat)
        out["contrib"] = cal.contributions(flat, self.weights)
        comp = cal.composite(flat, self.weights)
        out["composite_fixed"] = comp
        out["composite"] = self._baseline(mode).transform(comp) if self.adaptive else comp
        out["threshold"] = self.threshold(mode)
        out["alarm"] = self._apply_dwell(out["composite"] > out["threshold"])
        return out

    def _terms(self, xh, Zw, batch, with_rules):
        gd = neighbour_deviation_series(self.model, Zw, self.pd.plant, self.device,
                                        max(batch // 2, 8))
        acc = {"mse": [], "mae": [], "pc": [], "gd": [], "resid": [], "pc_rules": []}
        for i in range(0, len(Zw), batch):
            x = torch.from_numpy(Zw[i:i + batch]).to(self.device)
            g = torch.from_numpy(gd[i:i + batch]).to(self.device) if gd is not None else None
            t = score_terms(torch.from_numpy(xh[i:i + batch]).to(self.device), x, self.physics,
                            resid_clip=self.resid_clip, gd=g)
            for k in ("mse", "mae", "pc", "gd", "resid"):
                acc[k].append(t[k].cpu().numpy())
            if with_rules and "pc_rules" in t:
                acc["pc_rules"].append(t["pc_rules"].cpu().numpy())
        out = {k: np.concatenate(v) for k, v in acc.items() if v and k != "pc_rules"}
        if with_rules and acc["pc_rules"]:
            out["pc_rules"] = np.concatenate(acc["pc_rules"], axis=1)      # (R, n, L)
        return out

    # ── online ───────────────────────────────────────────────────────────────
    def reset(self):
        self.buf.clear()
        self._hot = 0
        if self._stream_base is not None:
            self._stream_base.reset()

    @torch.no_grad()
    def push(self, obs_raw: np.ndarray, with_rules: bool = False) -> Optional[Dict]:
        """Feed one observation; returns a score dict once the window is full."""
        self.buf.append(np.asarray(obs_raw, dtype=np.float32))
        if len(self.buf) < self.win:
            return None
        X = np.stack(self.buf)
        r = self.score_series_raw(X, with_rules=with_rules)
        res = {t: float(r[t][-1]) for t in TERMS}
        comp = float(r["composite_fixed"][-1])
        if self.adaptive:
            if self._stream_base is None:
                self._stream_base = self._baseline("last")
            comp = self._stream_base.push(comp)
        thr = self.threshold("last")      # NOT r["threshold"]: that one is the fixed variant
        self._hot = self._hot + 1 if comp > thr else 0
        res.update({"composite": comp, "composite_fixed": float(r["composite_fixed"][-1]),
                    "threshold": thr, "alarm": bool(self._hot >= self.dwell),
                    "contrib": {t: float(v[-1]) for t, v in r["contrib"].items()},
                    "resid": r["resid"][-1], "assdis": float(r["assdis"][-1])})
        if with_rules and "rules" in r:
            res["rules"] = dict(zip(self.rule_names, r["rules"][-1]))
        return res

    def score_series_raw(self, X: np.ndarray, with_rules: bool = False) -> Dict[str, np.ndarray]:
        """score_series without the batch drift transform — the streaming path
        keeps its own running baseline instead (one window has no history)."""
        was, self.adaptive = self.adaptive, False
        try:
            return self.score_series(X, mode="last", stride=1, with_rules=with_rules)
        finally:
            self.adaptive = was

    # ── evaluation against labels ────────────────────────────────────────────
    def evaluate(self, X_raw: np.ndarray, y: np.ndarray, mode="all", title=None, reference=None):
        """Honest report from baseline_eval (AUROC / PR-AUC / F1 vs random control)."""
        from baseline_eval import report
        r = self.score_series(X_raw, mode=mode)
        yy = np.asarray(y)[r["index"]]
        title = title or f"DIGITAL TWIN composite score — {self.pd.plant.upper()} (mode={mode}, w={self.weights})"
        return report(title, r["composite"], yy, threshold=r["threshold"], reference=reference), r


def top_channels(resid_row: np.ndarray, features: List[str], k: int = 5) -> List[tuple]:
    """the k channels with the largest |residual| — localisation for the UI."""
    order = np.argsort(-np.abs(resid_row))[:k]
    return [(features[i], float(resid_row[i])) for i in order]

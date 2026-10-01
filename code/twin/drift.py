"""
drift.py
========
``DriftBaseline`` — the robust trailing baseline used to cancel slow shifts in a
plant's normal operating point.

It lives in its own module, free of torch, so it can be imported and tested
without a GPU stack or a trained checkpoint.  ``twin.detector`` re-exports it,
so ``from twin.detector import DriftBaseline`` keeps working.
"""
from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


class DriftBaseline:
    """Robust trailing baseline: median and 1.4826·MAD of the score over the
    previous `blocks` blocks of `block` samples, skipping the most recent `lag`
    blocks so an excursion does not immediately raise its own baseline.

    Block-wise rather than per-sample so it costs O(n) rather than O(n·window),
    and because a baseline that only moves every few minutes is what a plant
    operator would actually trust.  Before enough history exists it falls back to
    the calibration's own median/MAD, i.e. the current fixed-threshold behaviour.
    """

    def __init__(self, block: int = 300, blocks: int = 6, lag: int = 1,
                 fallback: tuple = (0.0, 1.0), freeze_z: Optional[float] = 3.0):
        self.block, self.blocks, self.lag = int(block), int(blocks), int(lag)
        self.fallback = fallback
        # freeze_z: points that already scored this high do NOT feed the baseline.
        # Without it a sustained attack raises its own baseline and disappears —
        # measured on SWaT, point-wise recall collapsed to 1.8 % while segment
        # recall stayed at 0.59, i.e. onsets detected, the incident then masked.
        # When freezing leaves too little history the window falls back to the
        # calibration's fixed statistics, which is the conservative behaviour.
        self.freeze_z = freeze_z
        self.buf: deque = deque(maxlen=(self.blocks + self.lag) * self.block)
        self.keep: deque = deque(maxlen=(self.blocks + self.lag) * self.block)
        self._cur = fallback
        self._since = 0

    # ── batch ────────────────────────────────────────────────────────────────
    def _stats(self, w: np.ndarray):
        if len(w) < max(self.block, 8):
            return self.fallback
        m = float(np.median(w))
        mad = float(np.median(np.abs(w - m))) * 1.4826
        return m, max(mad, 1e-9)

    def transform(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        n = len(s)
        out = np.empty(n, dtype=np.float64)
        keep = np.ones(n, dtype=bool) if self.freeze_z is not None else None
        for i in range(int(np.ceil(n / self.block))):
            a, b = i * self.block, min((i + 1) * self.block, n)
            hi = max((i - self.lag) * self.block, 0)
            lo = max(hi - self.blocks * self.block, 0)
            w = s[lo:hi]
            if keep is not None:
                w = w[keep[lo:hi]]
            m, sd = self._stats(w)
            out[a:b] = (s[a:b] - m) / sd
            if keep is not None:
                keep[a:b] = out[a:b] <= self.freeze_z
        return out

    # ── streaming ────────────────────────────────────────────────────────────
    def reset(self):
        self.buf.clear(); self.keep.clear()
        self._cur, self._since = self.fallback, 0

    def push(self, v: float) -> float:
        """Normalise one score against the baseline, then remember it."""
        if self._since % self.block == 0:                    # refresh every block
            hist = np.asarray(self.buf, dtype=np.float64)
            usable = len(hist) - self.lag * self.block
            if usable > 0:
                w = hist[:usable]
                if self.freeze_z is not None:
                    w = w[np.asarray(self.keep, dtype=bool)[:usable]]
                self._cur = self._stats(w)
            else:
                self._cur = self.fallback
        self._since += 1
        m, sd = self._cur
        z = (float(v) - m) / sd
        self.buf.append(float(v))
        self.keep.append(self.freeze_z is None or z <= self.freeze_z)
        return z

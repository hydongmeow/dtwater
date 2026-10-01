"""
stream.py
=========
§3.1 — real-time monitoring bus.

    Bus                 in-process pub/sub on asyncio.Queue (default)
    RedisStreamsBus     same interface on Redis Streams (persistence), used
                        when ``redis`` is importable and a URL is given
    StagePublisher      one per process stage (P1…P6 / P1…P3); every Δt it
                        publishes {t, stage, tags, window (win, n_tags)} — a
                        small rolling window of *its own* sensors/actuators
    PlantSource         drives the twin (or CSV replay) and fans the
                        observation out to the stage publishers
    DetectorSubscriber  subscribes to all stage topics, re-assembles the full
                        plant window by timestep, scores it with the Detector
                        and publishes to the "scores" topic (UI reads that)

Run ``scripts/run_stream.py`` for a console demo.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from typing import Callable, Dict, List, Optional

import numpy as np

from .topology import group_tags


class Bus:
    """Topic → list of subscriber queues.

    publish() awaits when a subscriber's queue is full (back-pressure), so a slow
    detector throttles the source instead of losing stage messages — a lost
    message would mis-assemble a timestep and show up as a fake physics
    violation.  ``lossy=True`` restores drop-on-full for best-effort consumers."""

    def __init__(self, maxsize: int = 256, lossy: bool = False):
        self.topics: Dict[str, List[asyncio.Queue]] = {}
        self.maxsize, self.lossy = maxsize, lossy
        self.dropped = 0

    def subscribe(self, topic: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self.maxsize)
        self.topics.setdefault(topic, []).append(q)
        return q

    async def publish(self, topic: str, msg: dict):
        for q in self.topics.get(topic, []):
            if self.lossy:
                try:
                    q.put_nowait(msg)
                except asyncio.QueueFull:
                    self.dropped += 1
            else:
                await q.put(msg)


class RedisStreamsBus(Bus):
    """Persistent variant: XADD to 'wtdt:<topic>'. Subscribers still get in-process queues."""

    def __init__(self, url: str = "redis://localhost:6379", maxlen: int = 10_000, **kw):
        super().__init__(**kw)
        import redis.asyncio as redis           # optional dependency
        self.r = redis.from_url(url)
        self.maxlen = maxlen

    async def publish(self, topic: str, msg: dict):
        await super().publish(topic, msg)
        payload = {k: (json.dumps(v.tolist()) if isinstance(v, np.ndarray) else json.dumps(v))
                   for k, v in msg.items()}
        await self.r.xadd(f"wtdt:{topic}", payload, maxlen=self.maxlen, approximate=True)


class StagePublisher:
    def __init__(self, bus: Bus, stage: str, tags: List[str], tag_idx: Dict[str, int], win: int):
        self.bus, self.stage, self.tags, self.win = bus, stage, tags, win
        self.cols = np.array([tag_idx[t] for t in tags], dtype=int)
        self.buf: deque = deque(maxlen=win)

    async def on_observation(self, t: int, obs: np.ndarray):
        self.buf.append(obs[self.cols])
        await self.bus.publish(f"stage/{self.stage}",
                               {"t": t, "stage": self.stage, "tags": self.tags,
                                "window": np.stack(self.buf), "latest": obs[self.cols]})


class PlantSource:
    """Runs the twin (or replays an array) at `rate` steps per wall second."""

    def __init__(self, bus: Bus, features: List[str], plant: str, win: int,
                 step_fn: Callable[[], np.ndarray], rate: float = 50.0):
        self.bus, self.features, self.plant, self.step_fn, self.rate = bus, features, plant, step_fn, rate
        idx = {t: i for i, t in enumerate(features)}
        self.publishers = [StagePublisher(bus, st, tags, idx, win)
                           for st, tags in group_tags(features, plant).items()]
        self.t = 0

    async def run(self, n_steps: int):
        period = 1.0 / self.rate if self.rate > 0 else 0.0
        for _ in range(n_steps):
            obs = self.step_fn()
            await asyncio.gather(*(p.on_observation(self.t, obs) for p in self.publishers))
            self.t += 1
            if period:
                await asyncio.sleep(period)
        await self.bus.publish("control", {"t": self.t, "event": "end"})


class DetectorSubscriber:
    def __init__(self, bus: Bus, detector, features: List[str], plant: str,
                 on_score: Optional[Callable[[dict], None]] = None):
        self.bus, self.det, self.features, self.on_score = bus, detector, features, on_score
        self.groups = group_tags(features, plant)
        self.queues = {st: bus.subscribe(f"stage/{st}") for st in self.groups}
        self.ctrl = bus.subscribe("control")
        self.idx = {t: i for i, t in enumerate(features)}
        self.pending: Dict[int, Dict[str, np.ndarray]] = {}
        self.scores: deque = deque(maxlen=5000)

    async def run(self):
        done = False
        while True:
            idle = True
            for st, q in self.queues.items():
                while True:                                    # drain everything available
                    try:
                        msg = q.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    idle = False
                    self.pending.setdefault(msg["t"], {})[st] = msg["latest"]
            try:
                c = self.ctrl.get_nowait()
                done = done or c.get("event") == "end"
            except asyncio.QueueEmpty:
                pass
            for t in sorted(self.pending):                 # re-assemble complete timesteps in order
                parts = self.pending[t]
                if len(parts) < len(self.groups):
                    break
                obs = np.zeros(len(self.features), dtype=np.float32)
                for st, vals in parts.items():
                    for tag, v in zip(self.groups[st], vals):
                        obs[self.idx[tag]] = v
                del self.pending[t]
                r = self.det.push(obs)
                if r is not None:
                    r["t"] = t
                    self.scores.append(r)
                    await self.bus.publish("scores", {k: r[k] for k in ("t", "composite", "threshold", "alarm", "contrib")})
                    if self.on_score:
                        self.on_score(r)
            if done and idle and not self.pending:
                return
            await asyncio.sleep(0.001 if idle else 0)


async def run_pipeline(detector, features: List[str], plant: str, step_fn, n_steps: int,
                       rate: float = 200.0, on_score=None, bus: Optional[Bus] = None):
    bus = bus or Bus()
    src = PlantSource(bus, features, plant, detector.win, step_fn, rate)
    sub = DetectorSubscriber(bus, detector, features, plant, on_score)
    await asyncio.gather(src.run(n_steps), sub.run())
    return sub.scores, bus

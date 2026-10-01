"""
twin — digital twin for water-treatment security (SWaT / WADI).

Modules
-------
    topology    stage grouping + dependency graph (follows the two block diagrams)
    data        loading, cleaning, chronological splits, scalers, windowing
    simulator   physics-lite plant model (Δt = 1 s), least-squares calibration
    attacks     parametrised injection framework + native attack replay
    mitreattacks    MITRE ATT&CK for ICS techniques, effects, campaigns, impacts
    metreattack_simulator
                synthetic SWaT / WADI CSVs from the twin with ATT&CK attacks
    model       shared Anomaly-Transformer encoder with per-plant adapters
    losses      reconstruction MSE (locked) + MAE + physics-constraint scoring
    validation  held-out normal metrics and threshold calibration
    detector    online scoring of rolling windows
    stream      asyncio pub/sub: each stage publishes its rolling window
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:                      # baseline_*.py and piloss.py live here
    sys.path.insert(0, _ROOT)

__all__ = ["topology", "data", "simulator", "attacks", "mitreattacks",
           "metreattack_simulator", "model", "losses", "validation", "detector",
           "stream"]

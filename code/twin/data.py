"""
data.py
=======
Loading and splitting for SWaT and WADI, plus a synthetic fallback driven by
the simulator so the whole pipeline runs without the licensed CSVs.

Split protocol (chronological, no leakage)
------------------------------------------
    normal period  = everything before the first labelled attack row
        train_normal   : first (1 - holdout_frac) of the normal period
        holdout_normal : last holdout_frac of the normal period, NEVER used for
                         training or early stopping → §4 validation set
    test           = the attack period, with labels (native attacks, §5.2)

Scalers are fit on train_normal only:
    StandardScaler  → model input (as in baseline_anomalytran.py)
    MinMaxScaler    → physics rules (piloss thresholds are in [0,1] space)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .topology import group_tags

_WADI_LABEL_RE = re.compile(r"attack\s*lab", re.I)


def _min_level_gap(col: np.ndarray) -> float:
    """Smallest gap between two distinct observed levels of a discrete column."""
    u = np.unique(col)
    return float(np.min(np.diff(u))) if len(u) > 1 else 0.0


@dataclass
class PlantData:
    plant: str
    features: List[str]
    train: np.ndarray                    # (n_tr, d) raw units, normal
    holdout: np.ndarray                  # (n_ho, d) raw units, normal, unseen
    test: np.ndarray                     # (n_te, d) raw units
    y_test: np.ndarray                   # (n_te,) 0/1
    timestamps: Optional[pd.DatetimeIndex] = None
    std_scaler: Optional[StandardScaler] = None
    mm_scaler: Optional[MinMaxScaler] = None
    dropped_constant: List[str] = field(default_factory=list)
    synthetic: bool = False

    # ── convenience ──────────────────────────────────────────────────────────
    Z_CLIP = 20.0          # a reading 20σ out is still "very anomalous"; 10⁴σ would drown the window

    def fit_scalers(self, ref: Optional[np.ndarray] = None):
        """Fit mean/scale on train_normal only; use `ref` (the whole NORMAL period,
        never the attack period) purely to size the σ floor.

        Why `ref` matters: the floor used to be read off `train` alone, so a column
        that happens to be constant on the train slice but switches later got
        `rng == 0` → floor `1e-3`.  One unit of movement on such a column then maps
        to ~1000σ, clipped to Z_CLIP=20, and a *single* binary tag contributes
        20²/d to the MSE term — on WADI that is ~3.3 raw MSE against a held-out
        σ(mse) of ~0.3, i.e. ten sigma of composite from one channel, forever.
        Sizing the floor on the full normal period closes that hole.
        """
        self.std_scaler = StandardScaler().fit(self.train)
        ref = self.train if ref is None else np.asarray(ref, dtype=np.float64)
        rng = np.ptp(ref, axis=0)
        floor = np.where(rng > 0, 0.01 * rng, 1e-3)
        # low-cardinality (status / switch) columns: one step of the switch should read as a few σ,
        # not 20σ — otherwise a single standby pump or level switch that differs from training holds
        # the alarm on for the whole run
        n_unique = np.array([len(np.unique(ref[:, j])) for j in range(ref.shape[1])])
        low = n_unique <= 4
        floor = np.where(low, np.maximum(floor, 0.25 * rng), floor)
        # …and the smallest gap between two adjacent levels must still read as ≤4σ, which
        # is what actually bounds a one-step switch when there are 3–4 levels.
        gap = np.array([_min_level_gap(ref[:, j]) if low[j] else 0.0 for j in range(ref.shape[1])])
        floor = np.maximum(floor, gap / 4.0)
        self.std_scaler.scale_ = np.maximum(self.std_scaler.scale_, floor)
        self.mm_scaler = MinMaxScaler().fit(self.train)
        return self

    def z(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.std_scaler.transform(X), -self.Z_CLIP, self.Z_CLIP).astype(np.float32)

    def z_inv(self, Z: np.ndarray) -> np.ndarray:
        return self.std_scaler.inverse_transform(Z)

    def mm(self, X: np.ndarray) -> np.ndarray:
        return self.mm_scaler.transform(X).astype(np.float32)

    @property
    def d(self) -> int:
        return len(self.features)

    def groups(self):
        return group_tags(self.features, self.plant)

    def summary(self) -> str:
        return (f"[{self.plant}] d={self.d}  train={len(self.train):,}  "
                f"holdout={len(self.holdout):,}  test={len(self.test):,}  "
                f"attack_rate={self.y_test.mean():.2%}"
                f"{'  (SYNTHETIC)' if self.synthetic else ''}")


# ── generic cleaning ──────────────────────────────────────────────────────────

def _numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.apply(pd.to_numeric, errors="coerce")
    return out.loc[:, out.notna().any()]


def drop_constant(df: pd.DataFrame, verbose=True) -> Tuple[pd.DataFrame, List[str]]:
    const = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if verbose and const:
        print(f"[clean] dropped {len(const)} constant column(s): {const}")
    return df.drop(columns=const), const


def _fill(df: pd.DataFrame) -> pd.DataFrame:
    return df.interpolate(limit_direction="both").fillna(df.median(numeric_only=True))


def _clean_wadi_tag(c: str) -> str:
    c = str(c).strip()
    if "\\" in c:
        c = c.split("\\")[-1]
    return c


# ── SWaT ──────────────────────────────────────────────────────────────────────

def load_swat_frame(csv: str, verbose=True) -> Tuple[pd.DataFrame, np.ndarray, Optional[pd.DatetimeIndex]]:
    df = pd.read_csv(csv)
    df.columns = [str(c).strip() for c in df.columns]
    label_col = next((c for c in df.columns if re.search(r"normal.?/.?attack|label|attack", c, re.I)), None)
    if label_col is None:
        raise ValueError("SWaT csv has no Normal/Attack column")
    lab = df[label_col].astype(str).str.replace(" ", "").str.lower()
    y = lab.str.contains("attack").astype(int).values
    ts = None
    tcol = next((c for c in df.columns if "time" in c.lower()), None)
    if tcol is not None:
        ts = pd.to_datetime(df[tcol].astype(str).str.strip(), errors="coerce", dayfirst=True)
        order = np.argsort(ts.values, kind="mergesort")
        if not np.all(np.diff(order) == 1):
            if verbose:
                print("[prepare] rows not chronological; sorting by timestamp")
            df, y, ts = df.iloc[order], y[order], ts.iloc[order]
        ts = pd.DatetimeIndex(ts)
    n0 = len(df)
    dup = df.duplicated()
    if dup.any():
        if verbose:
            print(f"[clean] removed {int(dup.sum()):,} duplicate rows ({dup.mean():.1%})")
        df, y = df[~dup], y[~dup.values]
        ts = ts[~dup.values] if ts is not None else None
    feats = df.drop(columns=[c for c in (label_col, tcol) if c])
    feats = _fill(_numeric(feats))
    feats, _ = drop_constant(feats, verbose)
    if verbose:
        print(f"[swat] {n0:,} → {len(feats):,} rows, {feats.shape[1]} features, "
              f"attacks={int(y.sum()):,}")
    return feats, y, ts


# ── WADI ──────────────────────────────────────────────────────────────────────

def _read_wadi(path: str, header: Optional[int]) -> pd.DataFrame:
    if header is None:                       # sniff: first row that contains a tag-looking name
        with open(path, "r", errors="ignore") as f:
            for i, line in enumerate(f):
                if re.search(r"\d_[A-Z]+_\d{3}", line):
                    header = i
                    break
                if i > 10:
                    header = 0
                    break
    df = pd.read_csv(path, header=header, low_memory=False)
    df.columns = [_clean_wadi_tag(c) for c in df.columns]
    return df


def load_wadi_frames(normal_csv: str, attack_csv: str, header_normal=None,
                     header_attack=None, verbose=True):
    dn = _read_wadi(normal_csv, header_normal)
    da = _read_wadi(attack_csv, header_attack)
    lab_col = next((c for c in da.columns if _WADI_LABEL_RE.search(c)), None)
    if lab_col is None:
        raise ValueError("WADI attack csv has no 'Attack LABLE' column")
    lab = pd.to_numeric(da[lab_col], errors="coerce").fillna(1).values
    y = (lab == -1).astype(int) if (lab == -1).any() else (lab == 1).astype(int)
    meta = [c for c in da.columns if c.lower() in ("row", "date", "time") or c == lab_col]
    da = da.drop(columns=meta)
    dn = dn.drop(columns=[c for c in dn.columns if c.lower() in ("row", "date", "time")])
    common = [c for c in dn.columns if c in da.columns]
    dn, da = _numeric(dn[common]), _numeric(da[common])
    common = [c for c in dn.columns if c in da.columns]
    dn, da = _fill(dn[common]), _fill(da[common])
    dn, const = drop_constant(dn, verbose)
    da = da[dn.columns]
    if verbose:
        print(f"[wadi] normal={len(dn):,} attack-period={len(da):,} features={dn.shape[1]} "
              f"attacks={int(y.sum()):,}")
    return dn, da, y


# ── assembling PlantData ──────────────────────────────────────────────────────

def _split_normal(X: np.ndarray, holdout_frac: float):
    n_ho = int(len(X) * holdout_frac)
    return X[:-n_ho], X[-n_ho:]


def build_swat(csv: str, holdout_frac=0.15, verbose=True) -> PlantData:
    feats, y, ts = load_swat_frame(csv, verbose)
    X = feats.values.astype(np.float32)
    atk = np.flatnonzero(y == 1)
    b = int(atk[0]) if atk.size else len(X)
    tr, ho = _split_normal(X[:b], holdout_frac)
    pd_ = PlantData("swat", list(feats.columns), tr, ho, X[b:], y[b:], ts)
    pd_.fit_scalers(ref=X[:b])                      # σ floor sized on the whole normal period
    if verbose:
        print(pd_.summary())
    return pd_


def build_wadi(normal_csv: str, attack_csv: str, holdout_frac=0.15,
               header_normal=None, header_attack=None, verbose=True) -> PlantData:
    dn, da, y = load_wadi_frames(normal_csv, attack_csv, header_normal, header_attack, verbose)
    Xn = dn.values.astype(np.float32)
    tr, ho = _split_normal(Xn, holdout_frac)
    pd_ = PlantData("wadi", list(dn.columns), tr, ho, da.values.astype(np.float32), y)
    pd_.fit_scalers(ref=Xn)                         # σ floor sized on the whole normal period
    if verbose:
        print(pd_.summary())
    return pd_


def build_synthetic(plant: str, n_train=20_000, n_holdout=4_000, n_test=6_000,
                    seed=0, verbose=True) -> PlantData:
    """Physically consistent synthetic data from the twin (default when CSVs are absent)."""
    from .simulator import make_twin
    from .attacks import AttackSpec, random_attack_campaign
    tw = make_twin(plant, seed=seed)
    tw.warmup(600)
    tr = tw.run(n_train)
    ho = tw.run(n_holdout)
    campaign = random_attack_campaign(tw, n_test, n_attacks=6, seed=seed + 1)
    te, y = tw.run(n_test, attacks=campaign, return_labels=True)
    pd_ = PlantData(plant, list(tw.feature_names), tr, ho, te, y, synthetic=True)
    pd_.fit_scalers()
    if verbose:
        print(pd_.summary())
    return pd_


def load_plant(plant: str, data_dir: str = "data", holdout_frac=0.15,
               verbose=True, allow_synthetic=True) -> PlantData:
    """Real CSVs if present under data_dir, else synthetic."""
    plant = plant.lower()
    if plant == "swat":
        for name in ("swat/merged.csv", "swat.csv", "SWaT.csv"):
            p = os.path.join(data_dir, name)
            if os.path.exists(p):
                return build_swat(p, holdout_frac, verbose)
    else:
        cands = [("wadi/WADI_14days_new.csv", "wadi/WADI_attackdataLABLE.csv"),
                 ("WADI_14days_new.csv", "WADI_attackdataLABLE.csv"),
                 ("wadi/WADI_14days.csv", "wadi/WADI_attackdata.csv")]
        for n, a in cands:
            n, a = os.path.join(data_dir, n), os.path.join(data_dir, a)
            if os.path.exists(n) and os.path.exists(a):
                return build_wadi(n, a, holdout_frac, verbose=verbose)
    if not allow_synthetic:
        raise FileNotFoundError(f"no {plant} csv under {data_dir}")
    if verbose:
        print(f"[data] no {plant} csv under '{data_dir}' → synthetic data from the twin")
    return build_synthetic(plant, verbose=verbose)


# ── windowing ─────────────────────────────────────────────────────────────────

def windows(X: np.ndarray, win: int, stride: Optional[int] = None) -> np.ndarray:
    """(n, d) → (n_w, win, d).  stride=None → non-overlapping (baseline protocol)."""
    stride = stride or win
    n = len(X)
    if n < win:
        return np.empty((0, win, X.shape[1]), dtype=X.dtype)
    idx = np.arange(0, n - win + 1, stride)
    out = np.stack([X[i:i + win] for i in idx])
    return np.ascontiguousarray(out, dtype=np.float32)

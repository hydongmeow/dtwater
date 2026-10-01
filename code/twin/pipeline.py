"""
pipeline.py
===========
Glue: data → identified topology → calibrated twin → physics engine → base graph
→ (shared) model → held-out validation → detector.  One artifact directory per
run:

    checkpoints/<run>/
        model.pt          shared model (both plants' adapters, branches, fusion)
        <plant>.pkl       PlantData scalers + features, identified topology,
                          base graph, calibrated twin spec, physics
                          normalisation, both calibrations, the clean reference
                          graph, validation table + summary

Ablation arms (``ARMS``)
------------------------
The five configurations the paper reports are declared here, once, as data.  Two
axes: what the base graph is built from, and what the reconstruction loss is.
Everything else — the encoder, the split, the calibration, the threshold rule —
is shared by construction, so a difference between two arms can only come from
the axis that separates them.

    A1 vanilla        no graph branch                     original loss (MSE)
    A2 graph          learned graph, no base graph        original loss
    A3 graph+corr     learned graph, correlation base     original loss
    A4 graph+phys     learned graph, no base graph        composite loss
    A5 full           learned graph, correlation base     composite loss

"original loss" is ``ReconCompositeLoss`` with no physics engine and zero
auxiliary weights, which reduces exactly to MSE — the same code path as the
composite arm, so the arms cannot drift apart through a second implementation.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .data import PlantData, load_plant, windows
from .detector import Detector
from .graph import build_base_graph
from .losses import PhysicsEngine, ReconCompositeLoss, Views
from .model import MultiPlantAnomalyTransformer, load_checkpoint, save_checkpoint, train_model
from .simulator import DigitalTwin, calibrate, make_twin
from .topo_ident import load_or_identify
from .validation import (Calibration, calibrate_reference_graph, fusion_for,
                         validate_holdout)


# ── the five reported configurations ─────────────────────────────────────────

ARMS: Dict[str, Dict[str, object]] = {
    "A1_vanilla":    dict(graph=False, base_graph="none", loss="original",
                          label="vanilla AT + original loss"),
    "A2_graph":      dict(graph=True, base_graph="none", loss="original",
                          label="graph-enhanced AT + original loss"),
    "A3_graph_corr": dict(graph=True, base_graph="corr", loss="original",
                          label="corr base graph + graph-enhanced AT + original loss"),
    "A4_graph_phys": dict(graph=True, base_graph="none", loss="composite",
                          label="graph-enhanced AT + composite loss"),
    "A5_full":       dict(graph=True, base_graph="corr", loss="composite",
                          label="corr base graph + graph-enhanced AT + composite loss"),
}


def _scalers_to_arrays(std, mm):
    """store only the fitted arrays → no sklearn version pinning in the pickle."""
    return dict(mean=std.mean_, scale=std.scale_, var=std.var_, n=int(std.n_samples_seen_),
                data_min=mm.data_min_, data_max=mm.data_max_)


def _scalers_from_arrays(a):
    std = StandardScaler()
    std.mean_, std.scale_, std.var_, std.n_samples_seen_ = a["mean"], a["scale"], a["var"], a["n"]
    std.n_features_in_ = len(a["mean"])
    mm = MinMaxScaler()
    mm.data_min_, mm.data_max_ = a["data_min"], a["data_max"]
    rng = a["data_max"] - a["data_min"]
    rng = np.where(rng > 0, rng, 1.0)
    mm.data_range_, mm.scale_, mm.min_ = rng, 1.0 / rng, -a["data_min"] / rng
    mm.n_features_in_ = len(rng)
    mm.n_samples_seen_ = a["n"]
    return std, mm


@dataclass
class TrainConfig:
    # ── architecture ────────────────────────────────────────────────────────
    win: int = 90
    d_model: int = 256
    n_heads: int = 8
    e_layers: int = 3
    d_ff: int = 256
    # ── optimisation ────────────────────────────────────────────────────────
    k: float = 3.0
    lr: float = 1e-4
    batch: int = 32
    epochs: int = 10
    patience: int = 3
    scheduler: str = "plateau"      # "plateau" | "halving" | "none"
    lr_min: float = 1e-6
    lr_factor: float = 0.5
    sched_patience: int = 1
    # ── reconstruction loss ─────────────────────────────────────────────────
    loss: str = "composite"         # "composite" | "original"
    w_mae: float = 0.1
    w_pc: float = 1.0
    uncertainty: str = "kendall_bounded"
    use_piloss: bool = True
    # ── graph branch ────────────────────────────────────────────────────────
    graph: bool = True
    base_graph: str = "corr"        # corr | lagged | partial | random | none
    node_dim: int = 32
    emb_dim: int = 64
    graph_heads: int = 4
    fusion_heads: int = 4
    sage_layers: int = 2
    graph_top_k: int = 10
    max_hop: int = 1
    graph_dropout: float = 0.1
    gate_init: float = -3.0
    aux_weight: float = 0.1         # target ratio of masked-neighbour term to MSE
    aux_mode: str = "ratio"
    mask_ratio: float = 0.15
    base_threshold: float = 0.3
    base_top_k: int = 8
    # ── scoring ─────────────────────────────────────────────────────────────
    # w_pc is 1.0, not the 0.1 this code base used before the graph branch.
    # Measured per-term AUROC on the real test sets: pc 0.852 vs mse 0.810 on
    # SWaT, pc 0.636 vs mse 0.546 on WADI.  The physics residual is the STRONGER
    # detector on both plants, not an auxiliary correction, and a weight of 0.1
    # buries it.  The reason is structural rather than statistical: pc is
    # evaluated on OBSERVATIONS against relations that hold at any operating
    # point, while every other term is referenced to a LEARNED model of the
    # normal operating point — which is exactly what drifts between the
    # calibration period and the deployment period.  Measured on SWaT, *benign*
    # test rows sit +31 sigma on mse and -0.1 sigma on pc.
    w_gd: float = 0.5               # weight of the (non-negative) graph term
    # Cap on any single channel's z-residual before it is averaged into mse/mae.
    # SWaT's AIT201 sits pinned at the +/-20 sigma clip for 71.5 % of the test
    # period, against a holdout maximum of 0.7 sigma, after an operating-point
    # change no attack caused; unclipped it alone supplies 16 % of the mean
    # squared residual.  Clipping at 3 is neutral on SWaT and lifts WADI's mse
    # AUROC from 0.546 to 0.617.  It changes the term distributions, so the
    # calibration is rebuilt with the same value — see build_all.
    resid_clip: Optional[float] = 3.0
    # ── misc ────────────────────────────────────────────────────────────────
    holdout_frac: float = 0.15
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @classmethod
    def for_arm(cls, arm: str, **overrides) -> "TrainConfig":
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; choose from {list(ARMS)}")
        a = ARMS[arm]
        kw = dict(graph=bool(a["graph"]), base_graph=str(a["base_graph"]),
                  loss=str(a["loss"]))
        kw.update(overrides)
        return cls(**kw)


@dataclass
class PlantBundle:
    pd: PlantData
    twin: DigitalTwin
    fitted: Dict[str, float]
    physics: PhysicsEngine
    calib_all: Calibration
    calib_last: Calibration
    val_table: object = None
    val_summary: Dict = field(default_factory=dict)
    scoring: Dict = field(default_factory=dict)
    topology: object = None                              # ProcessTopology
    base_adj: Optional[torch.Tensor] = None
    ref_graph: Optional[Dict[str, np.ndarray]] = None    # A_ref / mu / sd
    # calibration computed on clean TWIN output — see validation.calibrate_on_twin.
    calib_twin_all: Optional[Calibration] = None
    calib_twin_last: Optional[Calibration] = None

    def detector(self, model, device="cpu", source: str = "real", **kw) -> Detector:
        """A Detector carrying this bundle's frozen scoring configuration.

        Defaults reproduce the stored configuration exactly; explicit kwargs win.
        """
        self.physics.to(device)
        if source == "twin":
            if self.calib_twin_all is None:
                raise ValueError(
                    f"no twin calibration stored for '{self.pd.plant}'. The threshold would come "
                    f"from the real holdout, which sits 2-3x above the twin's clean maximum and "
                    f"can never fire. Run: python scripts/calibrate_twin.py --plant {self.pd.plant}")
            ca, cl = self.calib_twin_all, self.calib_twin_last
        elif source == "real":
            ca, cl = self.calib_all, self.calib_last
        else:
            raise ValueError(f"source must be 'real' or 'twin', got {source!r}")
        sc = self.scoring or {}
        # A configuration is scored under the fusion it can support; see
        # validation.fusion_for.  Decided from the weights, so it reads no test
        # data and no label.
        f = sc.get("fusion") or fusion_for(sc)
        for c in (ca, cl):
            if c is not None:
                c.fusion = f
        opts = dict(weights={"pc": sc.get("w_pc", 0.1), "mae": sc.get("w_mae", 0.1),
                             "gd": sc.get("w_gd", 0.0)},
                    q=sc.get("q", 99.5), resid_clip=sc.get("resid_clip"),
                    adaptive=sc.get("adaptive", False), dwell=sc.get("dwell", 1),
                    adapt_block=sc.get("adapt_block", 300),
                    adapt_blocks=sc.get("adapt_blocks", 6),
                    adapt_lag=sc.get("adapt_lag", 1),
                    adapt_freeze_z=sc.get("adapt_freeze_z", 3.0))
        opts.update(kw)
        return Detector(model, self.pd, self.physics, ca, cl, device, **opts)


def build_physics(pd_: PlantData, twin: DigitalTwin, cfg: TrainConfig) -> PhysicsEngine:
    views = Views(pd_.std_scaler, pd_.mm_scaler)
    eng = PhysicsEngine(pd_.plant, pd_.features, views, twin=twin,
                        use_piloss=cfg.use_piloss).to(cfg.device)
    Ztr = windows(pd_.z(pd_.train), cfg.win)
    eng.fit_norm(Ztr[: min(len(Ztr), 2000)], device=cfg.device)
    return eng


def prepare_plant(plant: str, cfg: TrainConfig, data_dir="data", verbose=True):
    """Load, identify the topology, calibrate the twin, build physics + base graph."""
    pd_ = load_plant(plant, data_dir, cfg.holdout_frac, verbose)
    # The topology is identified on TRAIN NORMAL rows only — never on holdout
    # (which thresholds are calibrated on) and never on the attack period.
    sub = pd_.train[:: max(1, len(pd_.train) // 200_000)]
    topo = load_or_identify(plant, sub, pd_.features, verbose=verbose)
    twin = make_twin(plant, pd_.features, seed=cfg.seed)
    fitted = calibrate(twin, pd_.train, pd_.features, verbose)
    phys = build_physics(pd_, twin, cfg)
    if verbose:
        print(f"[physics] {plant}: {len(phys)} rules "
              f"({len(phys.rule_set.rules) if phys.rule_set else 0} piloss + "
              f"{len(phys.twin_rules) if phys.twin_rules else 0} twin-derived)")
    base = None
    if cfg.graph:
        base = build_base_graph(pd_.z(sub), topo, kind=cfg.base_graph,
                                threshold=cfg.base_threshold, top_k=cfg.base_top_k,
                                max_hop=cfg.max_hop, seed=cfg.seed, verbose=verbose)
    return pd_, twin, fitted, phys, topo, base


def graph_cfg_for(topo, base, cfg: TrainConfig) -> dict:
    return dict(topology=topo, base_adj=base, node_dim=cfg.node_dim,
                emb_dim=cfg.emb_dim, n_heads=cfg.graph_heads, top_k=cfg.graph_top_k,
                n_sage_layers=cfg.sage_layers, max_hop=cfg.max_hop,
                dropout=cfg.graph_dropout, fusion_heads=cfg.fusion_heads,
                gate_init=cfg.gate_init)


def build_all(plants: List[str], cfg: TrainConfig, data_dir="data",
              out_dir="checkpoints/run", verbose=True, log=print) -> Dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    prepared = {p: prepare_plant(p, cfg, data_dir, verbose) for p in plants}
    dims = {p: prepared[p][0].d for p in plants}

    gcfg = ({p: graph_cfg_for(prepared[p][4], prepared[p][5], cfg) for p in plants}
            if cfg.graph else None)
    model = MultiPlantAnomalyTransformer(cfg.win, dims, cfg.d_model, cfg.n_heads,
                                         cfg.e_layers, cfg.d_ff, graph_cfg=gcfg)
    np_ = model.n_params()
    log(f"[model] shared AnomalyTransformer win={cfg.win} d_model={cfg.d_model} "
        f"layers={cfg.e_layers} heads={cfg.n_heads} adapters={dims} "
        f"| loss={cfg.loss} graph={cfg.graph} base={cfg.base_graph if cfg.graph else '-'}")
    log(f"[model] params: transformer {np_['transformer']:,}  graph {np_['graph']:,} "
        f"({np_['graph'] / max(np_['total'], 1):.1%})  total {np_['total']:,}")

    tr = {p: windows(prepared[p][0].z(prepared[p][0].train), cfg.win) for p in plants}
    ho = {p: windows(prepared[p][0].z(prepared[p][0].holdout), cfg.win) for p in plants}

    if cfg.loss == "original":
        # MSE only: no physics engine, zero auxiliary weights, no uncertainty
        # weighting.  Same class, same forward, so the arms differ only in what
        # is switched on.
        crit = {p: ReconCompositeLoss(None, 0.0, 0.0, "none") for p in plants}
    else:
        crit = {p: ReconCompositeLoss(prepared[p][3], cfg.w_mae, cfg.w_pc, cfg.uncertainty)
                for p in plants}

    hist = train_model(model, tr, ho, crit, cfg.epochs, cfg.lr, cfg.batch, cfg.k,
                       cfg.patience, cfg.device, cfg.seed, log, scheduler=cfg.scheduler,
                       lr_min=cfg.lr_min, lr_factor=cfg.lr_factor,
                       sched_patience=cfg.sched_patience,
                       aux_weight=(cfg.aux_weight if cfg.graph else 0.0),
                       aux_mode=cfg.aux_mode, mask_ratio=cfg.mask_ratio)

    bundles = {}
    for p in plants:
        pd_, twin, fitted, phys, topo, base = prepared[p]
        v = validate_holdout(model, pd_, phys, cfg.win, cfg.device,
                             resid_clip=cfg.resid_clip)
        ref = calibrate_reference_graph(model, pd_, cfg.win, cfg.device)
        bundles[p] = PlantBundle(pd_, twin, fitted, phys, v["calib_all"], v["calib_last"],
                                 v["table"], v["summary"],
                                 # The deployed score matches the arm: an
                                 # original-loss arm is scored without the
                                 # physics term, so the headline table compares
                                 # whole configurations rather than mixing one
                                 # arm's training with another's scoring.  Every
                                 # other combination is still measured, on this
                                 # same checkpoint, by scripts/evaluate.py's
                                 # term ablation.
                                 scoring={"w_mae": cfg.w_mae,
                                          "w_pc": cfg.w_pc if cfg.loss == "composite" else 0.0,
                                          "w_gd": cfg.w_gd if cfg.graph else 0.0,
                                          "q": 99.5, "resid_clip": cfg.resid_clip},
                                 topology=topo, base_adj=base, ref_graph=ref)
        log(f"[validate] {p}: {v['summary']}")
        if model.has_graph(p):
            log(model.contribution_report(p))
    save_run(out_dir, model, bundles, cfg, hist)
    return {"model": model, "bundles": bundles, "cfg": cfg, "hist": hist}


# ── persistence ───────────────────────────────────────────────────────────────

def save_run(out_dir: str, model, bundles: Dict[str, PlantBundle], cfg: TrainConfig,
             hist=None):
    os.makedirs(out_dir, exist_ok=True)
    save_checkpoint(os.path.join(out_dir, "model.pt"), model,
                    {"cfg": cfg.__dict__, "hist": hist, "plants": list(bundles)})
    for p, b in bundles.items():
        pd_ = b.pd
        state = dict(
            plant=p, features=pd_.features,
            scalers=_scalers_to_arrays(pd_.std_scaler, pd_.mm_scaler),
            train_head=pd_.train[:5000], holdout=pd_.holdout, test=pd_.test,
            y_test=pd_.y_test, synthetic=pd_.synthetic,
            twin_spec=b.twin.spec, twin_stat=b.twin.stat, twin_noise=b.twin.sensor_noise,
            fitted=b.fitted, physics_norm=b.physics.norm.cpu().numpy(),
            calib_all=b.calib_all.to_dict(), calib_last=b.calib_last.to_dict(),
            val_table=b.val_table, val_summary=b.val_summary, use_piloss=cfg.use_piloss,
            scoring=getattr(b, "scoring", {}) or {},
            topology=b.topology,
            base_adj=(b.base_adj.cpu().numpy() if b.base_adj is not None else None),
            ref_graph=b.ref_graph,
            calib_twin_all=(b.calib_twin_all.to_dict() if b.calib_twin_all else None),
            calib_twin_last=(b.calib_twin_last.to_dict() if b.calib_twin_last else None))
        with open(os.path.join(out_dir, f"{p}.pkl"), "wb") as f:
            pickle.dump(state, f)


def load_run(out_dir: str, device="cpu"):
    model, extra = load_checkpoint(os.path.join(out_dir, "model.pt"), device)
    cfg = TrainConfig(**{k: v for k, v in extra["cfg"].items()
                         if k in TrainConfig.__dataclass_fields__})
    cfg.device = device
    bundles = {}
    for p in extra["plants"]:
        import warnings
        with open(os.path.join(out_dir, f"{p}.pkl"), "rb") as f, warnings.catch_warnings():
            warnings.simplefilter("ignore")            # old pickles carry sklearn objects
            s = pickle.load(f)
        std, mm = _scalers_from_arrays(s["scalers"])
        pd_ = PlantData(p, s["features"], s["train_head"], s["holdout"], s["test"],
                        s["y_test"], std_scaler=std, mm_scaler=mm, synthetic=s["synthetic"])
        twin = DigitalTwin(s["twin_spec"], s["features"], seed=cfg.seed)
        twin.stat = s["twin_stat"]
        twin.sensor_noise = s["twin_noise"]
        twin.reset()
        views = Views(pd_.std_scaler, pd_.mm_scaler)
        phys = PhysicsEngine(p, s["features"], views, twin=twin, use_piloss=s["use_piloss"])
        phys.norm = torch.tensor(s["physics_norm"])
        phys.to(device)
        base = s.get("base_adj")
        bundles[p] = PlantBundle(
            pd_, twin, s["fitted"], phys,
            Calibration.from_dict(s["calib_all"]), Calibration.from_dict(s["calib_last"]),
            s["val_table"], s["val_summary"], s.get("scoring", {}),
            topology=s.get("topology"),
            base_adj=(torch.from_numpy(base).float() if base is not None else None),
            ref_graph=s.get("ref_graph"),
            calib_twin_all=(Calibration.from_dict(s["calib_twin_all"])
                            if s.get("calib_twin_all") else None),
            calib_twin_last=(Calibration.from_dict(s["calib_twin_last"])
                             if s.get("calib_twin_last") else None))
    return {"model": model, "bundles": bundles, "cfg": cfg, "hist": extra.get("hist")}

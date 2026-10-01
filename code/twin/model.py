"""
model.py
========
One model for both plants, with an optional graph branch (§IV-2).

SWaT (d=45) and WADI (d=93) have different widths, so a single network needs
plant-specific *adapters* around a shared body:

    x (B, 90, d_plant) ─► DataEmbedding[plant] ─► shared Encoder (d_model, 3
    layers, 8 heads, anomaly-attention) ─► h_AT
                                              │
    x ─► GraphBranch[plant] ─► H_G ────────────┤
                                              ▼
                     GatedCrossAttentionFusion[plant] ─► h ─► Linear[plant] ─► x̂

Everything inside the encoder is the baseline's own code
(``baseline_anomalytran.py``), including the minimax association loss.  The
reconstruction criterion is ``losses.ReconCompositeLoss``, which reduces to
plain MSE when it is given no physics engine and zero auxiliary weights — that
is the "original loss" arm, and it is the *same code path*, so the arms cannot
drift apart from each other.

With ``graph_cfg=None`` the graph modules are not built at all and the forward
pass is byte-identical to the plain shared transformer.  With a graph branch the
fusion gate starts near-silent (``graph_branch.GATE_INIT``), so the model is
close to the plain transformer at step 0 and the branch has to earn its weight.

Differences from the baseline's training loop, all deliberate:
    * early stopping watches the HELD-OUT NORMAL set (the released code
      validates on the unlabelled test set, which leaks the attack period)
    * batches alternate between plants when several are given
    * the graph branch's auxiliary objective is added to the FIRST of the two
      minimax backward passes only — adding it to both applies its gradient
      twice per step
    * the checkpoint stores everything the detector needs to score online
"""
from __future__ import annotations

import os
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_anomalytran import (AnomalyAttention, AttentionLayer, DataEmbedding, Encoder,
                                  EncoderLayer, assoc_losses, my_kl_loss, _rescale)
from .graph_branch import (GATE_INIT, GATE_LR_MULT, ContributionMeter,
                           GatedCrossAttentionFusion, GraphBranch)
from .losses import ReconCompositeLoss


class MultiPlantAnomalyTransformer(nn.Module):
    """Shared anomaly-attention encoder, per-plant adapters, optional graph branch.

    ``graph_cfg`` maps a plant to the keyword arguments of :class:`GraphBranch`
    plus ``fusion_heads`` / ``gate_init``.  It is stored verbatim in ``hparams``
    so a checkpoint reloads the same architecture, including the identified
    topology and the base graph the branch was built on.
    """

    def __init__(self, win: int, plant_dims: Dict[str, int], d_model: int = 512,
                 n_heads: int = 8, e_layers: int = 3, d_ff: int = 512,
                 dropout: float = 0.0, activation: str = "gelu",
                 graph_cfg: Optional[Dict[str, dict]] = None):
        super().__init__()
        self.win, self.plant_dims = win, dict(plant_dims)
        self.d_model = d_model
        self.embed = nn.ModuleDict({p: DataEmbedding(d, d_model, dropout)
                                    for p, d in plant_dims.items()})
        self.encoder = Encoder(
            [EncoderLayer(AttentionLayer(AnomalyAttention(win, False, attention_dropout=dropout),
                                         d_model, n_heads),
                          d_model, d_ff, dropout=dropout, activation=activation)
             for _ in range(e_layers)],
            norm_layer=nn.LayerNorm(d_model))
        self.proj = nn.ModuleDict({p: nn.Linear(d_model, d) for p, d in plant_dims.items()})

        self.graph_cfg = dict(graph_cfg or {})
        self.branch = nn.ModuleDict()
        self.fusion = nn.ModuleDict()
        for p, cfg in self.graph_cfg.items():
            cfg = dict(cfg)
            f_heads = cfg.pop("fusion_heads", 4)
            gate_init = cfg.pop("gate_init", GATE_INIT)
            self.branch[p] = GraphBranch(win=win, **cfg)
            self.fusion[p] = GatedCrossAttentionFusion(
                d_model, cfg.get("node_dim", 32), n_heads=f_heads,
                dropout=dropout, gate_init=gate_init)
        self.meters = {p: ContributionMeter() for p in plant_dims}

        self.hparams = dict(win=win, plant_dims=dict(plant_dims), d_model=d_model,
                            n_heads=n_heads, e_layers=e_layers, d_ff=d_ff,
                            dropout=dropout, activation=activation,
                            graph_cfg=self.graph_cfg)

    # ── introspection ───────────────────────────────────────────────────────
    def has_graph(self, plant: str) -> bool:
        return plant in self.branch

    def n_params(self, plant: Optional[str] = None) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        gp = sum(p.numel() for n, p in self.named_parameters()
                 if n.startswith("branch.") or n.startswith("fusion."))
        return {"total": total, "graph": gp, "transformer": total - gp}

    # ── forward ─────────────────────────────────────────────────────────────
    def forward(self, x: torch.Tensor, plant: str, need_graph: bool = False):
        """Returns (x̂, series, prior, sigmas) — the baseline's own 4-tuple.

        With ``need_graph`` a fifth element, a dict of graph diagnostics, is
        appended; every caller that does not ask for it keeps the baseline
        signature, so ``assoc_losses`` and the scoring code are reused verbatim.
        """
        h = self.embed[plant](x)
        h_at, series, prior, sigmas = self.encoder(h)
        info: Dict[str, torch.Tensor] = {}
        if plant in self.branch:
            gb = self.branch[plant](x, need_graph=need_graph)
            fz = self.fusion[plant](h_at, gb["h_g"], need_attn=need_graph)
            h_out = fz["h"]
            if not self.training:
                self.meters[plant].update(h_at, fz["contrib"], gb.get("entropy"))
            if need_graph:
                info = {"A": gb.get("A"), "patch": gb.get("patch"), "corr": gb.get("corr"),
                        "fusion_attn": fz.get("attn"), "contrib": fz["contrib"],
                        "gamma": fz["gamma"], "h_at": h_at, "h_g": gb["h_g"],
                        "entropy": gb.get("entropy")}
        else:
            h_out = h_at
            if need_graph:
                info = {"h_at": h_at}
        out = self.proj[plant](h_out)
        return (out, series, prior, sigmas, info) if need_graph else (out, series, prior, sigmas)

    # ── the branch's own objective ──────────────────────────────────────────
    def masked_neighbour_loss(self, x: torch.Tensor, plant: str, mask_ratio: float = 0.15):
        return self.branch[plant].masked_neighbour_loss(x, mask_ratio)

    @torch.no_grad()
    def neighbour_deviation(self, x: torch.Tensor, plant: str,
                            per_channel: bool = False) -> torch.Tensor:
        return self.branch[plant].neighbour_deviation(x, per_channel=per_channel)

    def reset_meters(self):
        for m in self.meters.values():
            m.reset()

    def contribution_report(self, plant: str) -> str:
        if plant not in self.branch:
            return "[fusion] no graph branch on this plant"
        return self.meters[plant].report(self.d_model, self.fusion[plant].gamma)


# ── batching ──────────────────────────────────────────────────────────────────

def _batches(X: np.ndarray, batch: int, shuffle: bool, rng: np.random.Generator):
    idx = np.arange(len(X))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), batch):
        yield torch.from_numpy(X[idx[i:i + batch]])


def _interleave(iters: Dict[str, Iterable]):
    """round-robin over plants until all are exhausted."""
    its = {p: iter(it) for p, it in iters.items()}
    while its:
        for p in list(its):
            try:
                yield p, next(its[p])
            except StopIteration:
                del its[p]


# ── training ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_recon(model, X: np.ndarray, plant: str, crit: ReconCompositeLoss, device,
                   batch=64) -> float:
    model.eval()
    tot, n = 0.0, 0
    for xb in _batches(X, batch, False, np.random.default_rng(0)):
        xb = xb.to(device)
        out, *_ = model(xb, plant)
        tot += float(crit(out, xb)) * len(xb)
        n += len(xb)
    model.train()
    return tot / max(n, 1)


def train_model(model: MultiPlantAnomalyTransformer,
                train_windows: Dict[str, np.ndarray],      # plant → (n, win, d) z-space
                holdout_windows: Dict[str, np.ndarray],    # plant → (n, win, d) z-space
                criteria: Dict[str, ReconCompositeLoss],
                epochs: int = 10, lr: float = 1e-4, batch: int = 32, k: float = 3.0,
                patience: int = 3, device="cpu", seed: int = 0, log=print,
                scheduler: str = "plateau", lr_min: float = 1e-6, lr_factor: float = 0.5,
                sched_patience: int = 1, aux_weight: float = 0.1,
                aux_mode: str = "ratio", mask_ratio: float = 0.15,
                grad_clip: float = 5.0) -> Dict[str, List[float]]:
    """
    scheduler = "plateau"  ReduceLROnPlateau on the held-out loss: when it fails to improve
                           for `sched_patience` epochs, lr ← lr·lr_factor, floored at lr_min.
                           Early stopping (`patience`) still applies, so a plateau first
                           lowers the lr and only then, if that does not help, stops.
              = "halving"  the baseline's fixed lr·0.5^epoch, floored at lr_min
              = "none"     constant lr

    ``aux_weight`` is the masked-neighbour term's target RATIO to the
    reconstruction term (``aux_mode="ratio"``), not an absolute multiplier: the
    reconstruction sits near 0.06 on SWaT and 0.017 on WADI while the masked task
    starts near 1.0, so one constant cannot mean the same thing on both plants.
    Set ``aux_mode="fixed"`` for a literal multiplier.
    """
    rng = np.random.default_rng(seed)
    params = list(model.parameters()) + [p for c in criteria.values() for p in c.parameters()]
    # The fusion gates get their own, larger learning rate: softplus suppresses
    # their gradient by σ(g), which at the near-silent initialisation is a factor
    # of ~20.  See graph_branch.GATE_LR_MULT.
    gate_ids = {id(f.gate_logit) for f in model.fusion.values()}
    gates = [p for p in params if id(p) in gate_ids]
    rest = [p for p in params if id(p) not in gate_ids]
    groups = [{"params": rest, "lr": lr}]
    if gates:
        groups.append({"params": gates, "lr": lr * GATE_LR_MULT})
    opt = torch.optim.Adam(groups, lr=lr)
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=lr_factor,
                                                        patience=sched_patience, min_lr=lr_min)
             if scheduler == "plateau" else None)
    best, wait, best_state = float("inf"), 0, None
    hist: Dict[str, List[float]] = {"train": [], "holdout": [], "lr": [], "aux": []}
    model.to(device).train()
    for c in criteria.values():
        c.to(device)

    for ep in range(epochs):
        t0, sums, nb, aux_sum, aux_n = time.time(), {}, 0, 0.0, 0
        loaders = {p: _batches(X, batch, True, rng) for p, X in train_windows.items()}
        for plant, xb in _interleave(loaders):
            xb = xb.to(device)
            opt.zero_grad()
            out, series, prior, _ = model(xb, plant)
            rec, comp = criteria[plant](out, xb, return_components=True)
            s_loss, p_loss = assoc_losses(series, prior, model.win)

            aux_term = torch.zeros((), device=device)
            if model.has_graph(plant) and aux_weight > 0:
                aux, _ = model.masked_neighbour_loss(xb, plant, mask_ratio)
                if aux_mode == "ratio":
                    lam = (aux_weight * rec.detach() / aux.detach().clamp(min=1e-8)).clamp(max=10.0)
                else:
                    lam = torch.as_tensor(aux_weight, device=device)
                aux_term = lam * aux
                aux_sum += float(aux.detach())
                aux_n += 1

            (rec + aux_term - k * s_loss).backward(retain_graph=True)   # minimax, Eq. 5
            (rec + k * p_loss).backward()
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
            for kk, v in comp.items():
                sums[kk] = sums.get(kk, 0.0) + v
            nb += 1

        mean = {kk: v / max(nb, 1) for kk, v in sums.items()}
        ho = float(np.mean([evaluate_recon(model, X, p, criteria[p], device)
                            for p, X in holdout_windows.items()]))
        cur_lr = opt.param_groups[0]["lr"]
        aux_mean = aux_sum / max(aux_n, 1)
        hist["train"].append(mean.get("total", float("nan")))
        hist["holdout"].append(ho)
        hist["lr"].append(cur_lr)
        hist["aux"].append(aux_mean)
        log(f"  epoch {ep + 1:2d}/{epochs}  mse={mean.get('mse', 0):.5f}  "
            f"mae={mean.get('mae', 0):.5f}  pc={mean.get('pc', 0):.4f}  "
            f"aux={aux_mean:.5f}  total={mean.get('total', 0):.5f}  holdout={ho:.5f}  "
            f"lr={cur_lr:.1e}  ({time.time() - t0:.0f}s)")

        if ho < best - 1e-7:
            best, wait = ho, 0
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                log(f"  early stopping (patience {patience})")
                break
        if sched is not None:
            sched.step(ho)
        elif scheduler == "halving":
            for gi, g in enumerate(opt.param_groups):
                base = lr * (GATE_LR_MULT if gi else 1.0)
                g["lr"] = max(base * (0.5 ** (ep + 1)), lr_min)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return hist


# ── inference ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def reconstruct(model, Xw: np.ndarray, plant: str, device="cpu", batch: int = 128,
                temperature: float = 50.0) -> Tuple[np.ndarray, np.ndarray]:
    """(n, win, d) → (x̂ (n, win, d), association-discrepancy weight (n, win)).

    The second output is the paper's own AssDis-softmax weight, kept for
    reference and used by the temporal explanation."""
    model.eval()
    outs, ads = [], []
    for i in range(0, len(Xw), batch):
        xb = torch.from_numpy(Xw[i:i + batch]).to(device)
        out, series, prior, _ = model(xb, plant)
        sl = pl = 0.0
        for u in range(len(prior)):
            pn = _rescale(prior[u], model.win)
            sl = sl + my_kl_loss(series[u], pn.detach()) * temperature
            pl = pl + my_kl_loss(pn, series[u].detach()) * temperature
        ads.append(torch.softmax(-sl - pl, dim=-1).cpu().numpy())
        outs.append(out.cpu().numpy())
    return np.concatenate(outs), np.concatenate(ads)


@torch.no_grad()
def neighbour_deviation_series(model, Xw: np.ndarray, plant: str, device="cpu",
                               batch: int = 64) -> Optional[np.ndarray]:
    """(n, win, d) → (n, win) graph-branch neighbour deviation, or None without a branch."""
    if not model.has_graph(plant):
        return None
    model.eval()
    out = []
    for i in range(0, len(Xw), batch):
        xb = torch.from_numpy(Xw[i:i + batch]).to(device)
        out.append(model.neighbour_deviation(xb, plant).cpu().numpy())
    return np.concatenate(out)


# ── checkpoint ────────────────────────────────────────────────────────────────

def save_checkpoint(path: str, model: MultiPlantAnomalyTransformer,
                    extra: Optional[dict] = None):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    torch.save({"hparams": model.hparams, "state": model.state_dict(),
                "extra": extra or {}}, path)


def load_checkpoint(path: str, device="cpu") -> Tuple[MultiPlantAnomalyTransformer, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = MultiPlantAnomalyTransformer(**ck["hparams"])
    model.load_state_dict(ck["state"])
    model.to(device).eval()
    return model, ck["extra"]

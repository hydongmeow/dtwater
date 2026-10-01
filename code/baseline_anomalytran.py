"""
baseline_anomalytran.py
=======================
BASELINE ONLY — a faithful, self-contained reimplementation of

    Xu, Wu, Wang, Long. "Anomaly Transformer: Time Series Anomaly Detection
    with Association Discrepancy." ICLR 2022.

reproduced against *this project's* data handling (`dataset.py`) so its numbers
sit on exactly the same SWaT / WADI arrays as `run.py`.

Nothing in this file is imported by the project's own code and this file imports
nothing from the project except `dataset.py`. It is a reference point, not a
component.

What "faithful" means here
--------------------------
Everything below follows the paper (Sec. 3 + "Implementation details") and the
authors' released code (thuml/Anomaly-Transformer), including the parts that are
in the code but not the paper:

  * preprocessing     StandardScaler fit on TRAIN, applied to test
  * windows           fixed size 100, **non-overlapping** (step = win_size),
                      for train, val and test alike
  * validation set    the authors set `val = test` (unlabelled); early stopping
                      watches val reconstruction + association loss, patience 3
  * embedding         Conv1d(k=3, circular) token embedding + sinusoidal PE
  * anomaly-attention learnable per-position scale sigma; prior is a Gaussian
                      kernel over |i-j| with sigma = 3^(sigmoid(5*sigma)) - 1,
                      row-normalised ("Rescale") before every KL
  * losses            symmetrised KL both ways, averaged over layers;
                      minimax:  min-phase  L = rec - k * series_loss   (prior detached)
                                max-phase  L = rec + k * prior_loss    (series detached)
                      both backward()'d before a single optimiser step
  * criterion         AnomalyScore = Softmax(-AssDis * temperature) (x) ||x - x_hat||^2,
                      temperature = 50
  * threshold         percentile(concat(train_energy, test_energy), 100 - r),
                      r = 0.5 for SWaT, 1.0 elsewhere  (paper: "r = 0.1% for SMD,
                      0.5% for SWaT and 1% for other datasets")
  * evaluation        point adjustment (Xu et al. 2018), then Accuracy / P / R / F1

Deliberate, documented deviations
---------------------------------
  1. The authors ship pre-split `SWaT_train.csv` / `SWaT_test.csv`. This project
     has one merged file, so the split is taken the way `scoring.py` takes it:
     everything before the first `Attack` row is the normal training half.
     WADI comes from `dataset.load_wadi`, which already separates the two files.
  2. `--subsample` (default 1 = off) lets you stride the raw series before
     windowing, for a quick smoke run. Leave it at 1 for reportable numbers.

Reported numbers therefore correspond to Table 1 of the paper (SWaT row:
P 91.55 / R 96.73 / F1 94.07).

Run
---
    python baseline_anomalytran.py --dataset swat --csv swat/merged.csv
    python baseline_anomalytran.py --dataset wadi \
        --normal wadi/WADI_14days_new.csv --attack wadi/WADI_attackdataLABLE.csv \
        --anomaly-ratio 1.0
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-4                       # the authors' KL epsilon, kept verbatim


# ══════════════════════════════════════════════════════════════════════════════
# 1. EMBEDDING
# ══════════════════════════════════════════════════════════════════════════════

class TokenEmbedding(nn.Module):
    """Conv1d(kernel 3, circular padding) value embedding — as released."""

    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.conv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=1,
                              padding_mode="circular", bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in",
                                        nonlinearity="leaky_relu")

    def forward(self, x):                       # (B, L, C) -> (B, L, d)
        return self.conv(x.permute(0, 2, 1)).transpose(1, 2)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model).float()
        pos = torch.arange(0, max_len).float().unsqueeze(1)
        div = (torch.arange(0, d_model, 2).float()
               * -(math.log(10000.0) / d_model)).exp()
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class DataEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.value_embedding = TokenEmbedding(c_in, d_model)
        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.value_embedding(x) + self.position_embedding(x))


# ══════════════════════════════════════════════════════════════════════════════
# 2. ANOMALY-ATTENTION  (paper Eq. 2)
# ══════════════════════════════════════════════════════════════════════════════

class AnomalyAttention(nn.Module):
    """
    Two branches over the same window:

      series-association  S = Softmax(QK^T / sqrt(d))         — learned from data
      prior-association   P = Rescale(Gaussian(|i-j|; sigma)) — adjacent-concentrating

    `sigma` is produced per time point per head by a linear map of the input, so
    the prior can widen or narrow to match the local temporal pattern.
    """

    def __init__(self, win_size: int, mask_flag: bool = False,
                 scale=None, attention_dropout: float = 0.0):
        super().__init__()
        self.scale = scale
        self.dropout = nn.Dropout(attention_dropout)
        d = torch.arange(win_size)
        # |i - j| distance matrix, (L, L)
        self.register_buffer("distances",
                             (d.view(1, -1) - d.view(-1, 1)).abs().float())

    def forward(self, queries, keys, values, sigma):
        B, L, H, E = queries.shape
        scale = self.scale or 1.0 / math.sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        series = torch.softmax(scale * scores, dim=-1)             # (B,H,L,L)
        V = torch.einsum("bhls,bshe->blhe", self.dropout(series), values)

        sigma = sigma.transpose(1, 2)                              # (B,H,L)
        sigma = torch.sigmoid(sigma * 5) + EPS
        sigma = torch.pow(3, sigma) - 1
        sigma = sigma.unsqueeze(-1).repeat(1, 1, 1, L)             # (B,H,L,L)
        prior = self.distances.unsqueeze(0).unsqueeze(0).repeat(B, H, 1, 1)
        prior = (1.0 / (math.sqrt(2 * math.pi) * sigma)
                 * torch.exp(-prior ** 2 / (2 * sigma ** 2)))

        return V.contiguous(), series, prior, sigma


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, d_keys=None, d_values=None):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)
        self.norm = nn.LayerNorm(d_model)
        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.sigma_projection = nn.Linear(d_model, n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads

    def forward(self, queries, keys, values):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads
        x = queries
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)
        sigma = self.sigma_projection(x).view(B, L, H)

        out, series, prior, sigma = self.inner_attention(
            queries, keys, values, sigma)
        return self.out_projection(out.view(B, L, -1)), series, prior, sigma


# ══════════════════════════════════════════════════════════════════════════════
# 3. ENCODER  (paper Eq. 1)
# ══════════════════════════════════════════════════════════════════════════════

class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1,
                 activation="relu"):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x):
        new_x, attn, mask, sigma = self.attention(x, x, x)
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y), attn, mask, sigma


class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x):
        series_list, prior_list, sigma_list = [], [], []
        for layer in self.attn_layers:
            x, series, prior, sigma = layer(x)
            series_list.append(series)
            prior_list.append(prior)
            sigma_list.append(sigma)
        if self.norm is not None:
            x = self.norm(x)
        return x, series_list, prior_list, sigma_list


class AnomalyTransformer(nn.Module):
    def __init__(self, win_size, enc_in, c_out, d_model=512, n_heads=8,
                 e_layers=3, d_ff=512, dropout=0.0, activation="gelu"):
        super().__init__()
        self.embedding = DataEmbedding(enc_in, d_model, dropout)
        self.encoder = Encoder(
            [EncoderLayer(
                AttentionLayer(
                    AnomalyAttention(win_size, False, attention_dropout=dropout),
                    d_model, n_heads),
                d_model, d_ff, dropout=dropout, activation=activation)
             for _ in range(e_layers)],
            norm_layer=nn.LayerNorm(d_model))
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x):
        enc_out = self.embedding(x)
        enc_out, series, prior, sigmas = self.encoder(enc_out)
        return self.projection(enc_out), series, prior, sigmas


# ══════════════════════════════════════════════════════════════════════════════
# 4. ASSOCIATION DISCREPANCY  (paper Eq. 3)
# ══════════════════════════════════════════════════════════════════════════════

def my_kl_loss(p, q):
    """KL(p||q) summed over the association axis, averaged over heads -> (B, L)."""
    res = p * (torch.log(p + EPS) - torch.log(q + EPS))
    return torch.mean(torch.sum(res, dim=-1), dim=1)


def _rescale(prior_u, win_size):
    """Row-normalise the Gaussian prior into a distribution (paper: Rescale)."""
    return prior_u / torch.unsqueeze(
        torch.sum(prior_u, dim=-1), dim=-1).repeat(1, 1, 1, win_size)


def assoc_losses(series, prior, win_size):
    """
    Symmetrised, layer-averaged association discrepancy, split into the two
    detached views the minimax strategy needs (paper Eq. 5).

      series_loss : gradient flows into the SERIES branch (prior detached)
      prior_loss  : gradient flows into the PRIOR  branch (series detached)
    """
    series_loss = 0.0
    prior_loss = 0.0
    for u in range(len(prior)):
        pn = _rescale(prior[u], win_size)
        series_loss = series_loss + (
            torch.mean(my_kl_loss(series[u], pn.detach()))
            + torch.mean(my_kl_loss(pn.detach(), series[u])))
        prior_loss = prior_loss + (
            torch.mean(my_kl_loss(pn, series[u].detach()))
            + torch.mean(my_kl_loss(series[u].detach(), pn)))
    n = len(prior)
    return series_loss / n, prior_loss / n


# ══════════════════════════════════════════════════════════════════════════════
# 5. METRICS  (point adjustment, as in every SWaT/WADI paper)
# ══════════════════════════════════════════════════════════════════════════════

# Metrics, the PA%K adjustment and the random-score control live in
# `baseline_eval.py` so both baselines report identically comparable numbers.
from baseline_eval import point_adjust, prf_acc, roc_auc, report  # noqa: E402


# ══════════════════════════════════════════════════════════════════════════════
# 6. DATA — this project's `dataset.py`, windowed the paper's way
# ══════════════════════════════════════════════════════════════════════════════

def load_swat(csv, verbose=True):
    """Split the merged SWaT file exactly as scoring.py does: first attack row."""
    import pandas as pd
    from dataset import prepare_swat
    feats, y, _ = prepare_swat(pd.read_csv(csv), verbose=verbose)
    X = feats.values.astype(np.float32)
    yv = np.asarray(y).astype(int)
    atk = np.flatnonzero(yv == 1)
    if atk.size == 0:
        raise ValueError("no attack rows in the SWaT file")
    b = int(atk[0])
    if verbose:
        print(f"[split] first attack at row {b:,} | train(normal)={b:,} "
              f"test={len(yv) - b:,} (attack rate {yv[b:].mean():.2%})")
    return X[:b], X[b:], yv[b:], list(feats.columns)


def load_data(args):
    if args.dataset == "swat":
        Xtr, Xte, yte, names = load_swat(args.csv, verbose=not args.quiet)
    else:
        from dataset import load_wadi
        Xtr, Xte, yte, names = load_wadi(args.normal, args.attack,
                                         args.header_normal, args.header_attack,
                                         verbose=not args.quiet)
    if args.subsample > 1:
        Xtr = Xtr[::args.subsample]
        Xte = Xte[::args.subsample]
        yte = yte[::args.subsample]
        print(f"[subsample] stride {args.subsample} -> train={len(Xtr):,} "
              f"test={len(Xte):,}  (SMOKE RUN — not a reportable number)")
    return (np.ascontiguousarray(Xtr, dtype=np.float32),
            np.ascontiguousarray(Xte, dtype=np.float32),
            np.asarray(yte).astype(int), names)


def segment(X, win, y=None):
    """Non-overlapping windows — the released loader's step == win_size."""
    n = (len(X) // win) * win
    Xw = np.ascontiguousarray(X[:n].reshape(-1, win, X.shape[1]))
    if y is None:
        return Xw
    return Xw, y[:n]


class ArrayLoader:
    """Minimal batcher; avoids a DataLoader worker per batch on small machines."""

    def __init__(self, X, batch, shuffle=False):
        self.X, self.batch, self.shuffle = X, batch, shuffle

    def __len__(self):
        return (len(self.X) + self.batch - 1) // self.batch

    def __iter__(self):
        idx = np.arange(len(self.X))
        if self.shuffle:
            np.random.shuffle(idx)
        for i in range(0, len(idx), self.batch):
            yield torch.from_numpy(self.X[idx[i:i + self.batch]])


# ══════════════════════════════════════════════════════════════════════════════
# 7. TRAIN / SCORE  (the released Solver, condensed)
# ══════════════════════════════════════════════════════════════════════════════

def vali(model, loader, device, k, win):
    model.eval()
    l1, l2 = [], []
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device)
            out, series, prior, _ = model(xb)
            s_loss, p_loss = assoc_losses(series, prior, win)
            rec = F.mse_loss(out, xb)
            l1.append(float(rec - k * s_loss))
            l2.append(float(rec + k * p_loss))
    model.train()
    return float(np.mean(l1)), float(np.mean(l2))


def train(model, tr_loader, va_loader, device, args, win):
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best, wait, best_state = float("inf"), 0, None
    for ep in range(args.epochs):
        model.train()
        t0, rec_sum, nb = time.time(), 0.0, 0
        for xb in tr_loader:
            xb = xb.to(device)
            opt.zero_grad()
            out, series, prior, _ = model(xb)
            rec = F.mse_loss(out, xb)
            s_loss, p_loss = assoc_losses(series, prior, win)
            rec_sum += float(rec.detach()); nb += 1
            # minimax: two backward passes, ONE optimiser step (paper Eq. 5)
            (rec - args.k * s_loss).backward(retain_graph=True)
            (rec + args.k * p_loss).backward()
            opt.step()
        v1, _ = vali(model, va_loader, device, args.k, win)
        print(f"  epoch {ep + 1:2d}/{args.epochs}  rec={rec_sum / max(nb,1):.6f}  "
              f"vali={v1:.6f}  ({time.time() - t0:.0f}s)")
        if v1 < best - 1e-7:
            best, wait = v1, 0
            best_state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.patience:
                print(f"  early stopping (patience {args.patience})")
                break
        # the released code halves the LR after every epoch beyond the first
        # (adjust_learning_rate: lr * 0.5 ** (epoch - 1), called with epoch=ep+1)
        for g in opt.param_groups:
            g["lr"] = args.lr * (0.5 ** ep)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def energy(model, loader, device, temperature, win):
    """AnomalyScore = Softmax(-AssDis * T) (x) recon-error   (paper Eq. 6)."""
    model.eval()
    crit = nn.MSELoss(reduction="none")
    out_all = []
    for xb in loader:
        xb = xb.to(device)
        rec, series, prior, _ = model(xb)
        loss = torch.mean(crit(xb, rec), dim=-1)                    # (B, L)
        series_loss = prior_loss = 0.0
        for u in range(len(prior)):
            pn = _rescale(prior[u], win)
            series_loss = series_loss + my_kl_loss(series[u], pn.detach()) * temperature
            prior_loss = prior_loss + my_kl_loss(pn, series[u].detach()) * temperature
        metric = torch.softmax(-series_loss - prior_loss, dim=-1)   # (B, L)
        out_all.append((metric * loss).cpu().numpy().reshape(-1))
    return np.concatenate(out_all)


# ══════════════════════════════════════════════════════════════════════════════
# 8. MAIN
# ══════════════════════════════════════════════════════════════════════════════

def build_argparser():
    ap = argparse.ArgumentParser(description="Anomaly Transformer baseline")
    ap.add_argument("--dataset", choices=["swat", "wadi"], default="swat")
    ap.add_argument("--csv", default="swat/merged.csv")
    ap.add_argument("--normal", default="wadi/WADI_14days_new.csv")
    ap.add_argument("--attack", default="wadi/WADI_attackdataLABLE.csv")
    ap.add_argument("--header-normal", type=int, default=None)
    ap.add_argument("--header-attack", type=int, default=None)
    # --- paper hyper-parameters (Sec. 4, "Implementation details") ---
    ap.add_argument("--win-size", type=int, default=100)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--e-layers", type=int, default=3)
    ap.add_argument("--k", type=float, default=3.0, help="lambda in Eq. 4")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=50.0)
    ap.add_argument("--anomaly-ratio", type=float, default=None,
                    help="r in percent; default 0.5 for SWaT, 1.0 for WADI")
    # --- practical ---
    ap.add_argument("--pa-k", type=float, default=20.0,
                    help="K for the PA%%K row (Kim et al. 2022); 0 = ordinary "
                         "point adjustment, 100 = point-wise")
    ap.add_argument("--subsample", type=int, default=1,
                    help="stride the raw series (smoke runs only; 1 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--save-scores", default=None,
                    help="optional .npz path for (test energy, labels)")
    return ap


def main():
    args = build_argparser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.anomaly_ratio is None:
        args.anomaly_ratio = 0.5 if args.dataset == "swat" else 1.0
    win = args.win_size

    Xtr_raw, Xte_raw, yte, names = load_data(args)

    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(Xtr_raw)
    Xtr = scaler.transform(Xtr_raw).astype(np.float32)
    Xte = scaler.transform(Xte_raw).astype(np.float32)

    Xtr_w = segment(Xtr, win)
    Xte_w, y_w = segment(Xte, win, yte)
    # the released loader uses the (unlabelled) test set for validation
    Xva_w = Xte_w
    d = Xtr.shape[1]

    print(f"[data] {args.dataset}  d={d}  win={win}  "
          f"train_windows={len(Xtr_w):,}  test_windows={len(Xte_w):,}  "
          f"points={len(y_w):,}  attack_rate={y_w.mean():.2%}  device={device}")

    model = AnomalyTransformer(win, d, d, d_model=args.d_model,
                               n_heads=args.n_heads, e_layers=args.e_layers,
                               d_ff=args.d_ff, dropout=args.dropout).to(device)
    print(f"[model] AnomalyTransformer  d_model={args.d_model} layers={args.e_layers} "
          f"heads={args.n_heads} k={args.k} | "
          f"params={sum(p.numel() for p in model.parameters()):,}")

    tr_loader = ArrayLoader(Xtr_w, args.batch_size, shuffle=True)
    va_loader = ArrayLoader(Xva_w, args.batch_size)
    te_loader = ArrayLoader(Xte_w, args.batch_size)

    model = train(model, tr_loader, va_loader, device, args, win)

    e_tr = energy(model, ArrayLoader(Xtr_w, args.batch_size), device,
                  args.temperature, win)
    e_te = energy(model, te_loader, device, args.temperature, win)

    # threshold on the combined train+test energy — the released protocol
    thresh = float(np.percentile(np.concatenate([e_tr, e_te]),
                                 100 - args.anomaly_ratio))
    y = y_w.astype(int)

    ref = ("SWaT P 0.9155 R 0.9673 F1 0.9407 (Table 1)" if args.dataset == "swat"
           else "no WADI row in the paper")
    report(f"ANOMALY TRANSFORMER (Xu et al., ICLR 2022) — {args.dataset.upper()}"
           f"   [r={args.anomaly_ratio}%, threshold={thresh:.6g}]",
           e_te, y, threshold=thresh, k=args.pa_k, reference=ref)

    if args.save_scores:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_scores)) or ".",
                    exist_ok=True)
        np.savez_compressed(args.save_scores, energy=e_te, labels=y,
                            train_energy=e_tr, threshold=thresh)
        print(f"[saved] {args.save_scores}")


if __name__ == "__main__":
    main()

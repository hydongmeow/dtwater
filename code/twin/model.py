"""model.py - the temporal models.  Both read a window of standardised readings and reconstruct it; the detector uses the error of the last second.

    TCNAE    SWaT: temporal convolutional network (Bai et al. 2018) as an autoencoder; the last step of the encoder is the only path to the decoder
    TranAD   WADI: TranAD (Tuli et al., PVLDB 2022) with standardised inputs, linear input layers and the whole window as output
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEmbedding(nn.Module):
    def __init__(self, width, longest=5000):
        super().__init__()
        pe, pos = torch.zeros(longest, width), torch.arange(0, longest).float().unsqueeze(1)
        div = (torch.arange(0, width, 2).float() * -(math.log(10000.0) / width)).exp()
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.pe[:, :x.size(1)]


# ── TCN-AE ────────────────────────────────────────────────────────────────────

class CutEnd(nn.Module):
    """Removes the padding at the end, so that no second sees a later one."""

    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, x):
        return x[:, :, :-self.n].contiguous()


class TemporalBlock(nn.Module):
    """Two dilated causal convolutions with weight norm, ReLU and dropout, and a residual connection."""

    def __init__(self, width, kernel, dilation, dropout):
        super().__init__()
        pad, norm = (kernel - 1) * dilation, nn.utils.parametrizations.weight_norm
        self.net = nn.Sequential(norm(nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation)), CutEnd(pad), nn.ReLU(), nn.Dropout(dropout),
                                 norm(nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation)), CutEnd(pad), nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x):                                                      # (batch, width, seconds)
        return F.relu(self.net(x) + x)


class TCNAE(nn.Module):
    def __init__(self, width, heads, layers, dropout, kernel=3):
        super().__init__()
        self.enc, self.dec = (nn.Sequential(*[TemporalBlock(width, kernel, 2 ** i, dropout) for i in range(layers)]) for _ in range(2))
        self.pos = PositionalEmbedding(width)

    @staticmethod
    def input(features, width, dropout):
        return nn.Linear(features, width)

    def forward(self, x, embed, head):
        h = embed(x)
        code = self.enc(h.transpose(1, 2))[:, :, -1]
        z = code.unsqueeze(1).expand(-1, h.shape[1], -1) + self.pos(h)
        return [head(self.dec(z.transpose(1, 2)).transpose(1, 2))]


# ── TranAD ────────────────────────────────────────────────────────────────────

class TranADInput(nn.Module):
    """The encoder reads the window and the focus score, the decoders the window."""

    def __init__(self, features, width, dropout):
        super().__init__()
        self.enc, self.dec = nn.Linear(2 * features, width), nn.Linear(features, width)
        self.pos, self.drop = PositionalEmbedding(width), nn.Dropout(dropout)


class TranAD(nn.Module):
    input = TranADInput

    def __init__(self, width, heads, layers, dropout):
        super().__init__()
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, width, dropout, batch_first=True), layers, enable_nested_tensor=False)
        self.dec1, self.dec2 = (nn.TransformerDecoder(nn.TransformerDecoderLayer(width, heads, width, dropout, batch_first=True), 1) for _ in range(2))

    @staticmethod
    def read(x, focus, embed):
        pos = embed.pos(x)
        return embed.drop(embed.dec(x) + pos), embed.drop(embed.enc(torch.cat([x, focus], dim=-1)) + pos)

    def forward(self, x, embed, head):
        window, both = self.read(x, torch.zeros_like(x), embed)                # phase 1
        first = head(self.dec1(window, self.encoder(both)))
        window, both = self.read(x, (first - x) ** 2, embed)                   # phase 2: its error is the focus score
        return [first, head(self.dec2(window, self.encoder(both)))]


# ── the model of one plant ────────────────────────────────────────────────────

KINDS = dict(tcn=TCNAE, tranad=TranAD)


class TemporalModel(nn.Module):
    def __init__(self, kind, plant, features, width, heads, layers, dropout):
        super().__init__()
        self.plant = plant
        self.embed = nn.ModuleDict({plant: KINDS[kind].input(features, width, dropout)})
        self.encoder = KINDS[kind](width, heads, layers, dropout)
        self.proj = nn.ModuleDict({plant: nn.Linear(width, features)})

    def passes(self, x):
        """Every reconstruction of the window: one of TCN-AE, two of TranAD.  Training reads all of them (TRAINING.md)."""
        return self.encoder(x, self.embed[self.plant], self.proj[self.plant])

    def forward(self, x):                                                      # (batch, seconds, features) -> the same
        return self.passes(x)[-1]

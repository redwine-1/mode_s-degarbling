"""
Conv-TasNet adapter (Luo & Mesgarani, "Conv-TasNet: Surpassing Ideal Time-Frequency Magnitude
Masking for Speech Separation", IEEE/ACM TASLP 2019).

ConvTasNet/ is the official naplab repository (https://github.com/naplab/Conv-TasNet) and is
not modified. Only its TCN separator (ConvTasNet/utility/models.py) is used. Its TasNet class
(ConvTasNet/conv_tasnet.py) has a 1-channel real encoder/decoder built in, so the
encoder/decoder are re-created here with 2 channels (I, Q). This is the same change made for
Ind-CGRU. Everything else follows TasNet: linear encoder/decoder without bias, stride L/2,
TasNet's padding scheme, gLN + bottleneck inside the TCN, sigmoid masks.

Paper symbols (Table I) -> parameters of `build`:
    N  encoder filters                 L  encoder filter length (samples), stride L/2
    B  bottleneck = skip channels (Sc) H  channels in the conv blocks
    P  kernel size in the conv blocks  X  conv blocks per repeat      R  repeats
Paper defaults (Table II, best non-causal "Conv-TasNet-gLN"): N=512 L=16 B=Sc=128 H=512 P=3 X=8 R=3.
"""
import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]


def _load_tcn():
    # Load ConvTasNet/utility/models.py by path. Putting ConvTasNet/ on sys.path would expose
    # its generic package name `utility` to every other import.
    path = ROOT / "ConvTasNet" / "utility" / "models.py"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Clone the official repo into ConvTasNet/ first:\n"
            "  git clone https://github.com/naplab/Conv-TasNet.git ConvTasNet && rm -rf ConvTasNet/.git")
    spec = importlib.util.spec_from_file_location("naplab_convtasnet_models", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TCN


TCN = _load_tcn()


class ConvTasNet(nn.Module):
    """complex (B, T) -> complex (B, num_sources, T)."""

    def __init__(self, num_sources=2, N=512, L=16, B=128, H=512, P=3, X=8, R=3):
        super().__init__()
        self.num_sources = num_sources
        self.N = N
        self.L = L
        self.stride = L // 2                      # paper: 50% overlap

        # Encoder: linear, no bias (w = xU). 2 input channels = I and Q.
        self.encoder = nn.Conv1d(2, N, L, stride=self.stride, bias=False)
        # Separator: the original TCN (gLN on w, 1x1 bottleneck N->B, R x X blocks with
        # H channels and kernel P, skip channels = B, PReLU + 1x1 conv to num_sources*N).
        self.separator = TCN(N, N * num_sources, B, H, X, R, P, causal=False)
        self.receptive_field = self.separator.receptive_field      # in encoder frames
        # Decoder: linear, no bias (x_hat = wV). 2 output channels = I and Q.
        self.decoder = nn.ConvTranspose1d(N, 2, L, stride=self.stride, bias=False)

    def _pad(self, x):
        # Same scheme as TasNet.pad_signal: pad the end so the frames cover every sample,
        # then `stride` zeros on both sides.
        T = x.size(-1)
        rest = self.L - (self.stride + T % self.L) % self.L
        x = F.pad(x, (self.stride, rest + self.stride))
        return x, rest

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(1)
        batch, T = x.shape
        x = torch.stack([x.real, x.imag], dim=1)                     # (B, 2, T)
        x, rest = self._pad(x)

        w = self.encoder(x)                                          # (B, N, frames)
        masks = torch.sigmoid(self.separator(w))                     # (B, S*N, frames)
        masks = masks.view(batch, self.num_sources, self.N, -1)
        d = (w.unsqueeze(1) * masks).view(batch * self.num_sources, self.N, -1)

        y = self.decoder(d)                                          # (B*S, 2, T_padded)
        y = y[..., self.stride:self.stride + T]                      # drop the padding
        y = y.reshape(batch, self.num_sources, 2, T)
        return torch.complex(y[:, :, 0], y[:, :, 1])


def build(**params):
    """params: num_sources, N, L, B, H, P, X, R (see the module docstring)."""
    return ConvTasNet(**params)

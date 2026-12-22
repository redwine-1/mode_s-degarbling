"""
SepReformer adapter. The SepReformer/ folder is third-party code and is not modified;
this wrapper only makes it follow the shared interface (complex in, complex out).
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:          # SepReformer imports itself as `SepReformer.*`
    sys.path.insert(0, str(ROOT))

from SepReformer.models.SepReformer.model import Model  # noqa: E402


class SepReformerWrapper(nn.Module):
    """complex (B, T) -> complex (B, num_sources, T).

    SepReformer takes (B, 2, T) real (I, Q channels) and returns, per source, (B, 2, T').
    Its auxiliary per-stage outputs are ignored: the loss uses the final estimates only,
    exactly as for Ind-CGRU.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(1)
        T = x.size(-1)
        x = torch.stack([x.real, x.imag], dim=1)                   # (B, 2, T)
        estimates, _aux = self.model(x)                            # list of (B, 2, T')
        outs = []
        for e in estimates:
            e = e.float()                                          # complex needs fp32 under AMP
            e = nn.functional.pad(e, (0, max(0, T - e.size(-1))))[..., :T]
            outs.append(torch.complex(e[:, 0], e[:, 1]))
        return torch.stack(outs, dim=1)


def build(model_config="SepReformer/models/SepReformer/configs.yaml"):
    """model_config: SepReformer's own yaml (path relative to the repo root); its `config.model` is used."""
    path = Path(model_config)
    path = path if path.is_absolute() else ROOT / path
    with open(path) as f:
        cfg = yaml.full_load(f)["config"]["model"]
    return SepReformerWrapper(Model(**cfg))

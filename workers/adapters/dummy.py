"""Zero-checkpoint lightweight reference EEG adapter for instant CI and CPU verification."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import nn

try:
    from .base import EEGAdapter
except ImportError:
    from adapters.base import EEGAdapter


class _BandConvEncoder(nn.Module):
    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(1, embed_dim, kernel_size=15, stride=4, padding=7),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T] -> [B, C, S, D]
        b, c, t = x.shape
        h = self.proj(x.reshape(b * c, 1, t)).transpose(1, 2)
        return h.reshape(b, c, h.shape[1], h.shape[2])


class DummyEEGAdapter(EEGAdapter):
    name = "dummy-bandconv-32"
    native_view = "amplitude_uv100"
    pretraining_overlap = {}

    def __init__(self, embed_dim: int = 32):
        self.embed_dim = embed_dim
        self.model: Optional[nn.Module] = None

    def load(self, ckpt_path: Optional[str], device: str) -> Tuple[nn.Module, int]:
        self.model = _BandConvEncoder(self.embed_dim).to(device)
        if ckpt_path:
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state, strict=False)
        return self.model, self.embed_dim

    def embed(self, x: torch.Tensor, ch_names: List[str], ch_xyz: torch.Tensor, sfreq: int) -> torch.Tensor:
        assert self.model is not None
        return self.model(x)

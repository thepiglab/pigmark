"""PigMark adapter for Meta Universal Brain Model (`facebook/universal-brain-*`).

Uses the native EEG preprocessing view (`robust_scale`: per-recording per-channel
`(x - median) / IQR`, clipped to `[-20, 20]`, 200 Hz, 0.3-75 Hz, 50/60 Hz notch)
and explicit 3D MNI305 electrode coordinates in metres.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

try:
    from .base import EEGAdapter
except ImportError:
    from adapters.base import EEGAdapter


class UniversalBrainAdapter(EEGAdapter):
    name = "universal-brain-base"
    native_view = "robust_scale"
    pretraining_overlap: Dict[str, str] = {
        "gpangolin-finger-decoding": "none_known",
    }

    def __init__(self, model_size_or_path: str = "base"):
        self.model_size_or_path = model_size_or_path
        self.model: Optional[nn.Module] = None
        self.embed_dim: int = 768

    def load(self, ckpt_path: Optional[str], device: str) -> Tuple[nn.Module, int]:
        from universal_brain import load_encoder  # type: ignore

        src = ckpt_path or self.model_size_or_path
        if src.startswith("hf://facebook/universal-brain-"):
            src = src.rsplit("universal-brain-", 1)[-1]
        enc = load_encoder(src, device="eeg", progress=False)
        enc = enc.to(device)
        self.model = enc
        # Infer hidden dimension from encoder config or size name
        dim = int(getattr(enc, "embed_dim", 0) or getattr(enc, "dim", 0) or 0)
        if dim <= 0:
            if "xtiny" in src:
                dim = 128
            elif "tiny" in src:
                dim = 192
            elif "small" in src:
                dim = 384
            elif "large" in src:
                dim = 1024
            else:
                dim = 768
        self.embed_dim = dim
        return enc, dim

    def embed(
        self,
        x: torch.Tensor,
        ch_names: List[str],
        ch_xyz: torch.Tensor,
        sfreq: int,
        pos_is_mni_meters: bool = False,
    ) -> torch.Tensor:
        """Return `[B, D]` mean-pooled encoder representations.

        Args:
            x: `[B, C, T]` robust-scaled EEG at 200 Hz (clipped `[-20, 20]`).
            ch_xyz: `[C, 3]` or `[B, C, 3]` coordinates. If `pos_is_mni_meters=False`,
                unit-sphere RAS coordinates are scaled by typical head radius `0.095 m`.
        """
        assert self.model is not None, "Call load() before embed()"
        b, c, _ = x.shape
        pos = ch_xyz.to(device=x.device, dtype=torch.float32)
        if pos.ndim == 2:
            pos = pos.unsqueeze(0).expand(b, -1, -1)
        if pos.shape[-1] > 3:
            pos = pos[..., :3]
        if not pos_is_mni_meters:
            # Convert unit-sphere RAS coords into approximate MNI305 metres
            pos = pos * 0.095
        out = self.model(x=x, channel_positions=pos)
        if isinstance(out, dict):
            out = out.get("tokens", out.get("features", next(iter(out.values()))))
        if out.ndim == 3:
            return out.mean(dim=1)
        if out.ndim == 4:
            return out.mean(dim=(1, 2))
        return out

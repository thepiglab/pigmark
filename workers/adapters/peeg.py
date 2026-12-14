"""Universal PigMark adapter for pEEG v5-v9 foundation models.

Supports:
- pEEG-Flow (v5/v6/v7/v8, any width 6M-88M MoE) with unused U-Net decoder stripping & adaptive grad_ckpt
- pEEG v7/v8 2 Hz & Tri-Rate backbones (3.5M-314M)
- pEEG-Sphere (SH-FNO) & pEEG-Titans-ICU (O(1)-memory streaming)
- SR-pEEG v9 (strict single-window mode; causal/recording EA evaluated separately in Track 4)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

try:
    from .base import EEGAdapter
except ImportError:
    from adapters.base import EEGAdapter

_DECODER_PREFIXES = ("dec3", "dec2", "dec1", "dec0", "up", "skip", "out_")


class PEEGAdapter(EEGAdapter):
    name = "peeg"
    native_view = "amplitude_uv100"
    pretraining_overlap: Dict[str, str] = {
        "bcic-2a": "none_known",
        "bcic-2b": "none_known",
        "physionet-mi": "none_known",
        "bnci-p300": "none_known",
        "ssvep-nakanishi": "none_known",
        "inner-speech": "none_known",
        "sleep-edf": "none_known",
        "hmc": "none_known",
        "faced": "none_known",
        "eegmat": "none_known",
        "adftd": "none_known",
        "mumtaz2016": "none_known",
        "siena": "none_known",
        "chbmit": "none_known",
        "helsinki": "none_known",
        "cork-hie": "none_known",
        "seizeit2": "none_known",
        "hms-6": "none_known",
        "tuev": "none_known",
        "tuab": "none_known",
        "tusz": "none_known",
        "tuar": "none_known",
        "nmt-abnormal": "none_known",
        "erp-core": "none_known",
        "things-eeg": "none_known",
        "hbn-128ch": "none_known",
    }

    def __init__(self, strip_decoder: bool = True, smart_grad_ckpt: bool = True):
        self.strip_decoder = strip_decoder
        self.smart_grad_ckpt = smart_grad_ckpt
        self.model: Optional[nn.Module] = None
        self.arch: str = "peeg_flow"
        self.embed_dim: int = 512

    def load(self, ckpt_path: Optional[str], device: str) -> Tuple[nn.Module, int]:
        if not ckpt_path:
            raise ValueError("PEEGAdapter requires a checkpoint path")
        path = Path(ckpt_path)
        blob = torch.load(path, map_location="cpu", weights_only=False)
        cfg = blob.get("config", {}) if isinstance(blob, dict) else {}
        model_cfg = cfg.get("model", cfg) if isinstance(cfg, dict) else {}
        self.arch = str(model_cfg.get("arch", "peeg_flow"))

        # Try official eegfm v9 -> v8 -> v5-v7 unified loaders.
        model, dim = self._load_via_eegfm(path, self.arch, device)
        if self.strip_decoder and "flow" in self.arch:
            for name, param in model.named_parameters():
                if any(name.startswith(pref) or f".{pref}" in name for pref in _DECODER_PREFIXES):
                    param.requires_grad_(False)
        self.model = model.to(device)
        self.embed_dim = dim
        return self.model, dim

    def _load_via_eegfm(self, ckpt_path: Path, arch: str, device: str) -> Tuple[nn.Module, int]:
        if "v9" in arch or "sr_peeg" in arch:
            from eegfm.v9.sr_peeg_v9 import load_sr_peeg_v9  # type: ignore

            model = load_sr_peeg_v9(str(ckpt_path), device=device)
            return model, int(getattr(model, "embed_dim", 512))
        try:
            from eegfm.v8.eval_v8_bench import _v8_load_encoder  # type: ignore

            model, dim = _v8_load_encoder(str(ckpt_path), device=device)
            return model, int(dim)
        except Exception:
            from eegfm.eval.run import load_encoder  # type: ignore

            model, dim = load_encoder(str(ckpt_path), device=device)
            return model, int(dim)

    def embed(
        self,
        x: torch.Tensor,
        ch_names: List[str],
        ch_xyz: torch.Tensor,
        sfreq: int,
    ) -> torch.Tensor:
        assert self.model is not None
        b, c, t = x.shape
        # Construct 6D coordinates [x, y, z, 0, 0, 0] if model expects 6D electrode features.
        if ch_xyz.shape[-1] == 3:
            coords6 = torch.cat([ch_xyz, torch.zeros_like(ch_xyz)], dim=-1)
        else:
            coords6 = ch_xyz
        coords6 = coords6.unsqueeze(0).expand(b, -1, -1).to(x.device)

        if self.smart_grad_ckpt and hasattr(self.model, "cfg") and hasattr(self.model.cfg, "grad_ckpt"):
            n_tokens = c * max(t // 8, 1)
            self.model.cfg.grad_ckpt = "main" if n_tokens > 2500 else "none"

        if hasattr(self.model, "encode_features"):
            return self.model.encode_features(x, ch_coords=coords6)
        if hasattr(self.model, "embed"):
            ids = torch.arange(c, device=x.device).unsqueeze(0).expand(b, -1)
            out = self.model.embed(x, ids, ch_coords=coords6)
            if isinstance(out, dict):
                tokens = out.get("tokens", out.get("features"))
                if tokens is not None and tokens.ndim == 3 and tokens.shape[0] == b * c:
                    return tokens.unflatten(0, (b, c))
                return tokens
            return out
        return self.model(x, ch_coords=coords6)

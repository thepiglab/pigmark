"""PigMark adapter for REVE-base (recording_zscore native view + explicit 3D electrode coords)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

try:
    from .base import EEGAdapter
except ImportError:
    from adapters.base import EEGAdapter


class REVEAdapter(EEGAdapter):
    name = "reve-base"
    native_view = "recording_zscore"
    pretraining_overlap: Dict[str, str] = {
        "physionet-mi": "known",
        "sleep-edf": "known",
        "hmc": "known",
        "chbmit": "known",
        "tuev": "partial_tueg",
        "tuab": "partial_tueg",
        "tusz": "partial_tueg",
        "tuar": "partial_tueg",
        "bcic-2a": "none_known",
        "faced": "none_known",
        "hms-6": "none_known",
        "seizeit2": "none_known",
    }

    def __init__(self):
        self.ckpt_path: Optional[Path] = None
        self.model: Optional[nn.Module] = None
        self._cached_geom: Optional[Tuple[int, Tuple[str, ...], int]] = None

    def load(self, ckpt_path: Optional[str], device: str) -> Tuple[nn.Module, int]:
        if not ckpt_path:
            raise ValueError("REVEAdapter requires a checkpoint path")
        self.ckpt_path = Path(ckpt_path)
        self.model = nn.Identity().to(device)
        return self.model, 512

    def _ensure_model(self, ch_names: List[str], ch_xyz: torch.Tensor, n_times: int, sfreq: int, device: torch.device):
        geom = (n_times, tuple(ch_names), sfreq)
        if self._cached_geom == geom and not isinstance(self.model, nn.Identity):
            return
        from braindecode.models import REVE
        from safetensors.torch import load_file

        chs_info = []
        xyz_cpu = ch_xyz.detach().cpu().tolist()
        for i, name in enumerate(ch_names):
            entry = {"ch_name": name}
            if i < len(xyz_cpu):
                x, y, z = xyz_cpu[i][:3]
                entry["loc"] = [x * 0.095, y * 0.095, z * 0.095] + [0.0] * 9
            chs_info.append(entry)

        enc = REVE(
            n_outputs=None,
            n_times=n_times,
            n_chans=len(ch_names),
            chs_info=chs_info,
            sfreq=sfreq,
            on_non_divisible="pad",
        )
        if hasattr(enc, "proj_out"):
            enc.proj_out = nn.Identity()
        assert self.ckpt_path is not None
        raw = (
            load_file(self.ckpt_path, device="cpu")
            if self.ckpt_path.suffix == ".safetensors"
            else torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
        )
        params = set(dict(enc.named_parameters()))
        expected = enc.state_dict()
        for k, v in raw.items():
            clean = k.removeprefix("module.").removeprefix("backbone.").removeprefix("encoder.")
            if clean in params and v.shape == expected[clean].shape:
                expected[clean] = v
        enc.load_state_dict(expected, strict=True)
        self.model = enc.to(device)
        self._cached_geom = geom

    def embed(self, x: torch.Tensor, ch_names: List[str], ch_xyz: torch.Tensor, sfreq: int) -> torch.Tensor:
        self._ensure_model(ch_names, ch_xyz, x.shape[-1], sfreq, x.device)
        assert self.model is not None
        return self.model(x, return_features=True)["features"]

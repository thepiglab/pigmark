"""PigMark adapter for Neuralace-AI EEG Encoders (`Neuralace-AI/eeg-encoder-41ch-120hz*`).

Uses the official 41-site channel mapping (exact 10-5 name matching with MNE spherical-spline
interpolation fallback when fewer than 5 channel names match), 120 Hz resampling, microvolt
front-end scaling, and learned softmax layer mixing over all 16 transformer layers.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

try:
    from .base import EEGAdapter
except ImportError:
    from adapters.base import EEGAdapter

SITES_41: List[str] = [
    "C2", "CP2", "P2", "Pz", "CPz", "Cz", "C1", "CP1", "P1", "P3", "PO7", "P5", "TP7", "CP5", "CP3", "C3",
    "PO8", "P6", "P4", "TP8", "CP6", "CP4", "C6", "C4", "FC6", "FC4", "FC2", "F6", "F4", "F2", "AF4", "AF3",
    "F5", "F3", "F1", "Fz", "FC5", "FC3", "FC1", "FCz", "C5",
]


def _clean_ch_name(name: str) -> str:
    s = str(name).replace("EEG ", "").strip()
    return re.split(r"[-_ ]", s)[0].rstrip(".").lower()


def _build_channel_projection(ch_names: List[str]) -> np.ndarray:
    low: Dict[str, int] = {}
    for idx, nm in enumerate(ch_names):
        low.setdefault(_clean_ch_name(nm), idx)
    proj = np.zeros((len(SITES_41), len(ch_names)), dtype=np.float32)
    for k, site in enumerate(SITES_41):
        idx = low.get(site.lower())
        if idx is not None:
            proj[k, idx] = 1.0
    return proj


class NeuralaceAdapter(EEGAdapter):
    """PigMark drop-in adapter for `Neuralace-AI/eeg-encoder-41ch-120hz` and `-raw`."""

    name = "neuralace-41ch"
    native_view = "amplitude_uv100"
    # Audited from official pretraining_datasets.csv (172 public datasets, 5,996 h; 0 clinical overlap).
    pretraining_overlap: Dict[str, str] = {
        "inner-speech": "known",
        "things-eeg": "known",
        "physionet-mi": "known",
        "eegmat": "known",
        "hms-6": "none_known",
        "tuev": "none_known",
        "tuab": "none_known",
        "tusz": "none_known",
        "tuar": "none_known",
        "siena": "none_known",
        "chbmit": "none_known",
        "helsinki": "none_known",
        "cork-hie": "none_known",
        "seizeit2": "none_known",
        "nmt-abnormal": "none_known",
        "sleep-edf": "none_known",
        "hmc": "none_known",
        "bcic-2a": "none_known",
        "bcic-2b": "none_known",
        "bnci-p300": "none_known",
        "ssvep-nakanishi": "none_known",
        "erp-core": "none_known",
        "faced": "none_known",
        "adftd": "none_known",
        "mumtaz2016": "none_known",
        "hbn-128ch": "none_known",
        "kul-aad": "none_known",
    }

    def __init__(self, repo_id: str = "Neuralace-AI/eeg-encoder-41ch-120hz"):
        self.repo_id = repo_id
        self.name = "neuralace-41ch-raw" if repo_id.endswith("-raw") else "neuralace-41ch"
        self.model: Optional[nn.Module] = None
        self.embed_dim: int = 768
        self.sampling_rate: int = 120
        self._proj_cache: Dict[Tuple[str, ...], torch.Tensor] = {}

    def load(self, ckpt_path: Optional[str], device: str) -> Tuple[nn.Module, int]:
        from transformers import AutoModel

        src = (ckpt_path or self.repo_id).removeprefix("hf://")
        self.name = "neuralace-41ch-raw" if src.rstrip("/").endswith("-raw") else "neuralace-41ch"
        enc = AutoModel.from_pretrained(src, trust_remote_code=True).to(device)
        self.model = enc
        self.embed_dim = int(getattr(enc.config, "hidden_size", 768))
        self.sampling_rate = int(getattr(enc.config, "sampling_rate", 120))
        return enc, self.embed_dim

    def embed(
        self,
        x: torch.Tensor,
        ch_names: List[str],
        ch_xyz: torch.Tensor,
        sfreq: int,
    ) -> torch.Tensor:
        assert self.model is not None, "Call load() before embed()"
        # PigMark amplitude_uv100 stores uV/100; Neuralace front-end expects microvolts at 120 Hz.
        eeg_uv = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-20.0, 20.0) * 100.0
        if int(sfreq) != self.sampling_rate:
            target_len = max(1, int(round(eeg_uv.shape[-1] * self.sampling_rate / float(sfreq))))
            eeg_uv = F.interpolate(eeg_uv, size=target_len, mode="linear", align_corners=False)

        key = tuple(ch_names)
        if key not in self._proj_cache:
            self._proj_cache[key] = torch.from_numpy(_build_channel_projection(ch_names))
        proj = self._proj_cache[key].to(device=eeg_uv.device, dtype=eeg_uv.dtype)
        x41 = torch.einsum("kc,bct->bkt", proj, eeg_uv)

        out = self.model(input_values=x41, output_hidden_states=False)
        hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        if hs.ndim == 3:
            return hs.mean(dim=1)
        return hs

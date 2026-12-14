"""Base contract for PigMark v1.0 drop-in EEG model adapters (~20 lines per model)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn


class EEGAdapter(ABC):
    """Minimal contract to benchmark any EEG foundation model in PigMark."""

    name: str = "unnamed-eeg-model"
    native_view: str = "amplitude_uv100"  # "amplitude_uv100" | "recording_zscore" | "rrest_car"
    pretraining_overlap: Dict[str, str] = {}

    @abstractmethod
    def load(self, ckpt_path: Optional[str], device: str) -> Tuple[nn.Module, int]:
        """Load weights onto `device` and return `(backbone_module, embed_dim)`."""

    @abstractmethod
    def embed(
        self,
        x: torch.Tensor,
        ch_names: List[str],
        ch_xyz: torch.Tensor,
        sfreq: int,
    ) -> torch.Tensor:
        """Encode `[B, C, T]` EEG batch -> `[B, C, S, D]`, `[B, N, D]`, or `[B, D]` features."""

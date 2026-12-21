"""PigMark adapter for MIND-EEG (`OrangeJuicy/mind-eeg`, arXiv:2612.24072).

Uses MIND-EEG's native 200 Hz per-channel z-score view (`recording_zscore`, clipped to
`[-15, 15]`), official 95 mm head-sphere endpoint geometry (`channel_positions_head.json`)
with seamless 3D RAS coordinate fallback for non-registry electrodes, and the pretrained
`cls_query_token` attention pooling.

Set `MIND_EEG_REPO` to a local checkout of `https://github.com/OrangeP0P/mind-eeg` (or
install its `models` package on `PYTHONPATH`) and pass either a local `.safetensors`
checkpoint path or `hf://OrangeJuicy/mind-eeg` to `load()`.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

try:
    from .base import EEGAdapter
except ImportError:
    from adapters.base import EEGAdapter

_REF_SUFFIX_RE = re.compile(r"-(?:REF|LE|AR|AV|AVG|CAR|A1A2|M1M2)$", re.IGNORECASE)

_VARIANT_DIMS: Dict[str, int] = {
    "tiny": 384,
    "small": 384,
    "base": 512,
    "large": 640,
}


def _import_mind_pkg(repo_dir: Optional[Path] = None) -> dict:
    """Load `OrangeP0P/mind-eeg` `models` package without colliding with unrelated `models` modules."""
    root = repo_dir or (Path(os.environ["MIND_EEG_REPO"]).expanduser() if "MIND_EEG_REPO" in os.environ else None)
    if root is not None and (root / "models" / "__init__.py").is_file():
        pkg_name = "_pigmark_mind_eeg_pkg"
        if pkg_name not in sys.modules:
            pkg_dir = root / "models"
            spec = importlib.util.spec_from_file_location(
                pkg_name,
                pkg_dir / "__init__.py",
                submodule_search_locations=[str(pkg_dir)],
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load MIND-EEG package from {pkg_dir}")
            pkg = importlib.util.module_from_spec(spec)
            pkg.__path__ = [str(pkg_dir)]
            sys.modules[pkg_name] = pkg
            spec.loader.exec_module(pkg)
        coords_mod = importlib.import_module(f"{pkg_name}.coordinates")
        mind_mod = importlib.import_module(f"{pkg_name}.mind")
    else:
        coords_mod = importlib.import_module("models.coordinates")
        mind_mod = importlib.import_module("models.mind")

    return {
        "MIND": mind_mod.MIND,
        "CommonHeadRegistry": coords_mod.CommonHeadRegistry,
        "REGION_ANCHORS": coords_mod.REGION_ANCHORS,
        "_region_membership": coords_mod._region_membership,
        "_resolve_channel_endpoints": coords_mod._resolve_channel_endpoints,
        "_registry_system": coords_mod._registry_system,
    }


def _normalize_channel_name(name: str) -> str:
    s = str(name).strip()
    if ":" in s:
        s = s.split(":", 1)[1].strip()
    if s.upper().startswith("EEG "):
        s = s[4:].strip()
    return _REF_SUFFIX_RE.sub("", s).strip()


def _infer_variant(ckpt_path: Optional[str], default: str = "base") -> str:
    if not ckpt_path:
        return default
    low = Path(ckpt_path).name.lower()
    for v in ("tiny", "small", "base", "large"):
        if f"-{v}" in low or f"_{v}" in low:
            return v
    return default


class MindEEGAdapter(EEGAdapter):
    """PigMark drop-in adapter for MIND-EEG (`tiny`, `small`, `base`, `large`)."""

    name = "mind-eeg-base"
    native_view = "recording_zscore"
    # Audited directly from Table 9 (353 datasets, 798,943.36 h) of arXiv:2612.24072v1.
    # Note: 743,602.60 h (93.1%) is an undisclosed "Clinical EEG dataset".
    pretraining_overlap: Dict[str, str] = {
        "tuab": "known",
        "tuar": "known",
        "tusz": "known",
        "tuev": "partial_tueg",
        "chbmit": "known",
        "sleep-edf": "known",
        "physionet-mi": "known",
        "inner-speech": "known",
        "adftd": "known",
        "hms-6": "none_known",
        "siena": "none_known",
        "helsinki": "none_known",
        "cork-hie": "none_known",
        "seizeit2": "none_known",
        "nmt-abnormal": "none_known",
        "hmc": "none_known",
        "bcic-2a": "none_known",
        "bcic-2b": "none_known",
        "bnci-p300": "none_known",
        "ssvep-nakanishi": "none_known",
        "erp-core": "none_known",
        "faced": "none_known",
        "eegmat": "none_known",
        "things-eeg": "none_known",
        "mumtaz2016": "none_known",
        "hbn-128ch": "none_known",
        "kul-aad": "none_known",
    }

    def __init__(
        self,
        variant: str = "base",
        repo_dir: Optional[str] = None,
        channel_system: str = "10-5",
        pooling: str = "last",
        grad_ckpt_min_tokens: int = 512,
    ):
        if variant not in _VARIANT_DIMS:
            raise ValueError(f"Unknown MIND-EEG variant {variant!r}; choose from {tuple(_VARIANT_DIMS)}")
        self.variant = variant
        self.name = f"mind-eeg-{variant}"
        self.repo_dir = Path(repo_dir).expanduser() if repo_dir else None
        self.channel_system = channel_system
        self.pooling = pooling
        self.grad_ckpt_min_tokens = int(grad_ckpt_min_tokens)
        self.model: Optional[nn.Module] = None
        self.embed_dim: int = _VARIANT_DIMS[variant]
        self._mods: Optional[dict] = None
        self._geom_cache: Dict[Tuple[str, ...], Tuple[torch.Tensor, ...]] = {}

    def load(self, ckpt_path: Optional[str], device: str) -> Tuple[nn.Module, int]:
        self._mods = _import_mind_pkg(self.repo_dir)
        variant = _infer_variant(ckpt_path, default=self.variant)
        self.variant = variant
        self.name = f"mind-eeg-{variant}"

        if not ckpt_path or ckpt_path.startswith("hf://"):
            from huggingface_hub import hf_hub_download

            repo_id = (ckpt_path or "hf://OrangeJuicy/mind-eeg").removeprefix("hf://")
            local_ckpt = Path(hf_hub_download(repo_id=repo_id, filename=f"mind-{variant}.safetensors"))
        else:
            p = Path(ckpt_path).expanduser()
            local_ckpt = (p / f"mind-{variant}.safetensors") if p.is_dir() else p

        mind_cls = self._mods["MIND"]
        model = mind_cls.from_pretrained(local_ckpt, variant=variant).to(device)
        self.model = model
        self.embed_dim = int(model.embed_dim)
        return model, self.embed_dim

    def _resolve_geometry(
        self,
        ch_names: List[str],
        ch_xyz: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = tuple(ch_names)
        if key not in self._geom_cache:
            assert self._mods is not None
            registry = self._mods["CommonHeadRegistry"]()
            system_id = self._mods["_registry_system"](self.channel_system)
            resolve_ep = self._mods["_resolve_channel_endpoints"]
            region_fn = self._mods["_region_membership"]
            anchors = np.asarray(
                [registry.endpoint("standard_1005", nm).xyz for nm in self._mods["REGION_ANCHORS"]],
                dtype=np.float32,
            )

            xyz_cpu = ch_xyz.detach().cpu().numpy().astype(np.float64) if ch_xyz is not None else None
            a_vals, b_vals, valid_vals = [], [], []
            for idx, raw_name in enumerate(ch_names):
                point, pair = resolve_ep(registry, system_id, str(raw_name))
                if point is None and pair is None:
                    cleaned = _normalize_channel_name(raw_name)
                    if cleaned and cleaned != str(raw_name):
                        point, pair = resolve_ep(registry, system_id, cleaned)
                if point is not None:
                    a_vals.append(point.xyz)
                    b_vals.append((0.0, 0.0, 0.0))
                    valid_vals.append(False)
                elif pair is not None:
                    ep_a, ep_b = pair
                    a_vals.append(ep_a.xyz)
                    b_vals.append(ep_b.xyz)
                    valid_vals.append(True)
                else:
                    xyz_a: Optional[np.ndarray] = None
                    if xyz_cpu is not None and idx < len(xyz_cpu):
                        v = xyz_cpu[idx, :3]
                        nrm = float(np.linalg.norm(v))
                        if np.isfinite(v).all() and nrm > 1e-6:
                            xyz_a = (v / nrm) * 0.095
                    if xyz_a is None:
                        up = str(raw_name).upper()
                        if "BTE" in up and ("L" in up or "LEFT" in up):
                            ep = registry.endpoint("standard_1005", "TP9")
                            xyz_a = np.asarray(ep.xyz, dtype=np.float64)
                        elif "BTE" in up and ("R" in up or "RIGHT" in up):
                            ep = registry.endpoint("standard_1005", "TP10")
                            xyz_a = np.asarray(ep.xyz, dtype=np.float64)
                        else:
                            theta = np.pi * (idx + 0.5) / max(len(ch_names), 1)
                            xyz_a = np.asarray([np.cos(theta), np.sin(theta), 0.2], dtype=np.float64)
                            xyz_a = xyz_a / np.linalg.norm(xyz_a) * 0.095
                    a_vals.append((float(xyz_a[0]), float(xyz_a[1]), float(xyz_a[2])))
                    b_vals.append((0.0, 0.0, 0.0))
                    valid_vals.append(False)

            a_np = np.asarray(a_vals, dtype=np.float32)
            b_np = np.asarray(b_vals, dtype=np.float32)
            valid_np = np.asarray(valid_vals, dtype=np.bool_)
            reg_a = region_fn(a_np, anchors, 0.35)
            reg_b = np.zeros_like(reg_a)
            if valid_np.any():
                reg_b[valid_np] = region_fn(b_np[valid_np], anchors, 0.35)
            self._geom_cache[key] = (
                torch.from_numpy(a_np),
                torch.from_numpy(b_np),
                torch.from_numpy(valid_np),
                torch.from_numpy(reg_a),
                torch.from_numpy(reg_b),
            )
        return tuple(t.to(device) for t in self._geom_cache[key])  # type: ignore[return-value]

    def embed(
        self,
        x: torch.Tensor,
        ch_names: List[str],
        ch_xyz: torch.Tensor,
        sfreq: int,
    ) -> torch.Tensor:
        assert self.model is not None, "Call load() before embed()"
        eeg = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
        mean = eeg.mean(dim=-1, keepdim=True)
        std = eeg.std(dim=-1, keepdim=True).clamp_min(1e-5)
        eeg = ((eeg - mean) / std).clamp(-15.0, 15.0)

        target_sfreq = int(round(float(self.model.encoder.sampling_rate)))
        if int(sfreq) != target_sfreq:
            target_len = max(1, int(round(eeg.shape[-1] * target_sfreq / float(sfreq))))
            eeg = F.interpolate(eeg, size=target_len, mode="linear", align_corners=False)

        patch_size = int(self.model.encoder.patch_size)
        if eeg.shape[-1] < patch_size:
            eeg = F.pad(eeg, (0, patch_size - eeg.shape[-1]))

        a_xyz, b_xyz, b_valid, reg_a, reg_b = self._resolve_geometry(ch_names, ch_xyz, eeg.device)
        tokens, times = self.model.encoder.tokenize(
            eeg,
            a_xyz,
            b_xyz,
            b_valid,
            reg_a,
            reg_b,
        )
        if self.model.training and tokens.shape[1] >= self.grad_ckpt_min_tokens:
            def _block(attn: nn.Module, ff: nn.Module, h: torch.Tensor, tpos: torch.Tensor) -> torch.Tensor:
                h = attn(h, time_positions=tpos) + h
                return ff(h) + h

            for attn, ff in self.model.encoder.transformer.layers:
                tokens = checkpoint(_block, attn, ff, tokens, times, use_reentrant=False)
        else:
            tokens = self.model.encoder.transformer(tokens, return_out_layers=False, time_positions=times)
        if self.pooling == "tokens":
            return tokens
        if self.pooling == "last_avg":
            return tokens.mean(dim=1)
        query = self.model.cls_query_token.to(dtype=tokens.dtype).expand(tokens.shape[0], -1, -1)
        scores = torch.matmul(query.float(), tokens.float().transpose(-1, -2)) / (self.embed_dim**0.5)
        weights = torch.softmax(scores, dim=-1).to(dtype=tokens.dtype)
        return torch.matmul(weights, tokens).squeeze(1)

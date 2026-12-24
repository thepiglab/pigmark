"""PigMark adapter for OpView (`Anony-0x3f/opview-v2-30k`, arXiv:2612.31108v1).

Supports BOTH modes via `arm`:
  - `arm="O"` (`opview-operators`, Classical, 0 learned params): runs all five
    official parameter-free OpView observation operators (Waveform, Dynamics,
    Frequency, Relation, Projective) projected with the official O-arm CountSketch.
  - `arm="T"` (`opview-v2-30k`, External-FM, 19.3M inference params): loads all five
    pretrained OpView v2 30k encoders and projects tokens through OpView's
    differentiable CountSketch readout so gradients flow end-to-end during T3.

Set `OPVIEW_REPO` to a local checkout of `https://github.com/RedForestLonvor/OpView`
(or install `opview` on `PYTHONPATH`) and pass either a local checkpoint folder or
`hf://Anony-0x3f/opview-v2-30k` to `load()`.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

try:
    from .base import EEGAdapter
except ImportError:
    from adapters.base import EEGAdapter

VIEWS: Tuple[str, ...] = ("waveform", "dynamics", "frequency", "relation", "projective")

# Fixed-width montage-aware CountSketch widths per view (total D = 1,312).
PIGMARK_SKETCH_WIDTHS: Dict[str, Dict[str, dict]] = {
    "encoder": {
        "waveform": {"macro": 128, "micro": 128},
        "dynamics": {"dense": 256},
        "frequency": {"dense": 256},
        "relation": {"anchor": 64, "summary": 16, "scale": 16},
        "projective": {"dense": 256},
    },
    "operator": {
        "waveform": {"moments": 256},
        "dynamics": {"moments": 256},
        "frequency": {"power": 128, "coherence": 128},
        "relation": {
            "local": {"shape": 72, "scale": 24},
            "pooled": {"shape_mean": 32, "shape_std": 32, "scale_mean": 16, "scale_std": 16},
        },
        "projective": {"moments": 256},
    },
}

VIEW_OUTPUT_DIMS: Dict[str, int] = {
    "waveform": 256,
    "dynamics": 256,
    "frequency": 256,
    "relation": 288,
    "projective": 256,
}
TOTAL_EMBED_DIM: int = sum(VIEW_OUTPUT_DIMS.values())  # 1312

_LEGACY_1020_ALIASES: Dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
}


def _ensure_opview_importable(repo_dir: Optional[Path] = None) -> None:
    root = repo_dir or (Path(os.environ["OPVIEW_REPO"]).expanduser() if "OPVIEW_REPO" in os.environ else None)
    if root is not None and (root / "opview" / "__init__.py").is_file():
        s = str(root)
        if s not in sys.path:
            sys.path.insert(0, s)


def _fibonacci_point_085(index: int, total: int) -> np.ndarray:
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    z = 1.0 - 0.85 * (index / max(total - 1, 1))
    r = math.sqrt(max(0.0, 1.0 - z * z))
    theta = golden_angle * index
    return np.array([r * math.cos(theta), r * math.sin(theta), z], dtype=np.float64) * 0.085


def _resolve_opview_xyz(ch_names: Sequence[str], ch_xyz: Optional[torch.Tensor]) -> np.ndarray:
    from opview.data.geometry import HEAD_RADIUS_M, normalize_channel, standard_1005_positions

    table = standard_1005_positions()
    coords_cpu = ch_xyz.detach().cpu().numpy().astype(np.float64) if ch_xyz is not None else None
    C = len(ch_names)
    pts = np.zeros((C, 3), dtype=np.float64)

    for i, raw_name in enumerate(ch_names):
        s = str(raw_name).strip()
        if ":" in s:
            s = s.split(":", 1)[1].strip()
        norm = _LEGACY_1020_ALIASES.get(normalize_channel(s), normalize_channel(s))
        if norm in table:
            v = table[norm]
            r = float(np.linalg.norm(v))
            if r > 1e-8 and np.isfinite(v).all():
                pts[i] = v / r * HEAD_RADIUS_M
                continue
        if coords_cpu is not None and i < len(coords_cpu):
            v = coords_cpu[i, :3]
            r = float(np.linalg.norm(v))
            if r > 1e-6 and np.isfinite(v).all():
                pts[i] = v / r * HEAD_RADIUS_M
                continue
        pts[i] = _fibonacci_point_085(i, max(C, 2))

    for i in range(C):
        for j in range(i):
            if np.linalg.norm(pts[i] - pts[j]) < 1e-4:
                jitter = _fibonacci_point_085(i * 7 + j + 1, max(C * 8, 16)) * (0.002 / HEAD_RADIUS_M)
                v = pts[i] + jitter
                pts[i] = v / np.linalg.norm(v) * HEAD_RADIUS_M

    return np.ascontiguousarray(pts, dtype=np.float32)


def _resample_to_256_whole_seconds(x_uv: torch.Tensor, sfreq: int) -> torch.Tensor:
    x_f = x_uv.float()
    T = int(x_f.shape[-1])
    if int(sfreq) != 256:
        T_out = max(256, int(round(T * 256.0 / float(sfreq))))
        X = torch.fft.rfft(x_f, dim=-1)
        n_in = X.shape[-1]
        n_out = T_out // 2 + 1
        if n_out > n_in:
            if T % 2 == 0:
                X = X.clone()
                X[..., -1] = X[..., -1] * 0.5
            X_res = torch.cat((X, X.new_zeros(*X.shape[:-1], n_out - n_in)), dim=-1)
        elif n_out < n_in:
            X_res = X[..., :n_out].clone()
            if T_out % 2 == 0:
                X_res[..., -1] = X_res[..., -1] * 2.0
        else:
            X_res = X
        x_256 = torch.fft.irfft(X_res, n=T_out, dim=-1) * (float(T_out) / float(T))
    else:
        x_256 = x_f

    T_cur = int(x_256.shape[-1])
    if T_cur < 256:
        x_256 = F.pad(x_256, (0, 256 - T_cur), mode="replicate")
    elif T_cur % 256 != 0:
        x_256 = F.pad(x_256, (0, 256 - (T_cur % 256)), mode="replicate")
    return x_256


def _ensure_relation_tables(rel_model: nn.Module) -> None:
    """Fill missing (support, K) standardization tables from nearest pretraining K (zero target leakage)."""
    from opview.models.relation import SUPPORTS

    existing = dict(rel_model.table_indices)
    for s in SUPPORTS:
        cap = int(rel_model.supports[s].anchors)
        avail_ks = sorted(k for (sup, k) in existing if sup == s)
        if not avail_ks:
            continue
        for k in range(2, cap + 1):
            if (s, k) in rel_model.table_indices:
                continue
            k_ref = min(avail_ks, key=lambda cand: (abs(cand - k), cand))
            sm_ref, sr_ref, scm_ref, scr_ref = rel_model.table(s, k_ref)
            p_ref = k_ref * (k_ref - 1) // 2
            p_new = k * (k - 1) // 2
            shape_mean_new = torch.cat(
                (
                    sm_ref[:, :k_ref].mean(dim=1, keepdim=True).expand(6, k),
                    sm_ref[:, k_ref : k_ref + p_ref].mean(dim=1, keepdim=True).expand(6, p_new),
                    sm_ref[:, k_ref + p_ref :].mean(dim=1, keepdim=True).expand(6, p_new),
                ),
                dim=1,
            )
            shape_family_rms_new = torch.cat(
                (
                    sr_ref[:, :k_ref].mean(dim=1, keepdim=True),
                    sr_ref[:, k_ref : k_ref + p_ref].mean(dim=1, keepdim=True),
                    sr_ref[:, k_ref + p_ref :].mean(dim=1, keepdim=True),
                ),
                dim=1,
            )
            rel_model.add_table(
                {
                    "support_seconds": int(s),
                    "anchors": int(k),
                    "shape_mean": shape_mean_new.detach().cpu(),
                    "shape_family_rms": shape_family_rms_new.detach().cpu(),
                    "scale_mean": scm_ref.detach().cpu(),
                    "scale_rms": scr_ref.detach().cpu(),
                }
            )


class _OpViewBackbone(nn.Module):
    """Unified 5-view OpView module supporting both `arm="O"` (0 params) and `arm="T"` (19.3M)."""

    def __init__(self, weights_dir: Path, arm: str, device: str | torch.device) -> None:
        super().__init__()
        from opview.features.count_sketch import load_calibration
        from opview.hub import from_pretrained

        self.weights_dir = Path(weights_dir)
        self.arm = arm
        self.root_cfg = json.loads((self.weights_dir / "config.json").read_text())
        self.readout_cfg = self.root_cfg["readout"]
        self.seed = int(self.readout_cfg["seed"])
        self.relation_cfg = dict(self.readout_cfg.get("relation", {}))
        self.out_dim = TOTAL_EMBED_DIM
        self._readouts_cache: Dict[Tuple[str, int], object] = {}

        if arm == "O":
            self.encoders = nn.ModuleDict()
            self._calibrations = {v: load_calibration(self.weights_dir / v / "calibration.npz")[0] for v in VIEWS}
            self._view_configs = {
                v: json.loads((self.weights_dir / v / "config.json").read_text())["resolved_config"] for v in VIEWS
            }
        elif arm == "T":
            pt = from_pretrained(self.weights_dir, views=VIEWS, device=device)
            _ensure_relation_tables(pt.encoders["relation"])
            for v in VIEWS:
                for aux in ("latent_interface", "bandpower_head"):
                    if hasattr(pt.encoders[v], aux) and isinstance(getattr(pt.encoders[v], aux), nn.Module):
                        setattr(pt.encoders[v], aux, nn.Identity())
                pt.encoders[v].requires_grad_(True)
            self.encoders = nn.ModuleDict({v: pt.encoders[v] for v in VIEWS})
            self._calibrations = pt.calibrations
            self._view_configs = pt.configs
        else:
            raise ValueError(f"arm must be 'O' or 'T', got {arm!r}")

    def _get_readout(self, view: str, samples_256: int):
        from opview.features.readout import Readout, arm_options, standardize_setting

        key = (view, int(samples_256))
        if key not in self._readouts_cache:
            opts = arm_options(view, self.arm, samples_256, self.relation_cfg)
            std = standardize_setting(self.readout_cfg, view, self.arm)
            self._readouts_cache[key] = Readout(
                view, self.arm, self._calibrations[view], PIGMARK_SKETCH_WIDTHS, self.seed, opts, std
            )
        return self._readouts_cache[key]

    def _encode_view_tokens(self, view: str, x_256: torch.Tensor, xyz: torch.Tensor, options: Mapping) -> dict:
        from opview.features.export import encode
        from opview.features.readout import RELATION_SUPPORTS, _empty, arm_tokens

        if self.arm == "O":
            return arm_tokens(view, "O", None, self._view_configs[view], x_256, xyz, options)
        model = self.encoders[view]
        if "supports" in options:
            single = {k: v for k, v in options.items() if k != "supports"}
            read = {
                s: encode(view, model, x_256, xyz, **dict(single, support_seconds=s))["tokens"]
                for s in options["supports"]
            }
            first = read[options["supports"][0]]
            return {
                f"{name}@support{s}": block
                for s in RELATION_SUPPORTS
                for name, block in (read[s] if s in read else {n: _empty(b) for n, b in first.items()}).items()
            }
        return encode(view, model, x_256, xyz, **options)["tokens"]

    def forward(self, x_uv: torch.Tensor, xyz: torch.Tensor, sfreq: int = 200) -> torch.Tensor:
        # Only FFT resampling and float64 CountSketch require autocast disabled; the 5 OpView
        # encoders run under CUDA bf16 autocast (matching opview/pretrain/train.py) with their
        # own internal float32/float64 operator guards, unlocking bf16 FlashAttention.
        with torch.amp.autocast(device_type=x_uv.device.type, enabled=False):
            x_256 = _resample_to_256_whole_seconds(x_uv, sfreq)
        B, C, T_256 = x_256.shape
        xyz = xyz.to(device=x_256.device, dtype=torch.float32)

        parts: List[torch.Tensor] = []
        for view in VIEWS:
            width = VIEW_OUTPUT_DIMS[view]
            if (view == "relation" and C < 3) or (view == "projective" and C < 4):
                parts.append(x_256.new_zeros((B, width), dtype=torch.float32))
                continue
            ro = self._get_readout(view, T_256)
            toks = self._encode_view_tokens(view, x_256, xyz, ro.options)
            with torch.amp.autocast(device_type=x_uv.device.type, enabled=False):
                vec = torch.nan_to_num(ro.differentiable(toks).float(), nan=0.0, posinf=0.0, neginf=0.0)
            parts.append(vec)
        return torch.cat(parts, dim=1)


class OpViewAdapter(EEGAdapter):
    """PigMark drop-in adapter for OpView (`arm="T"` 19.3M FM or `arm="O"` 0M Classical)."""

    name = "opview-v2-30k"
    native_view = "amplitude_uv100"
    # Audited from OpView `docs/data.md` (61 public datasets, 2,321 h; 5/27 PigMark overlaps).
    pretraining_overlap: Dict[str, str] = {
        "physionet-mi": "known",
        "erp-core": "known",
        "faced": "known",
        "hmc": "known",
        "siena": "known",
        "tuab": "none_known",
        "tuar": "none_known",
        "tusz": "none_known",
        "tuev": "none_known",
        "chbmit": "none_known",
        "hms-6": "none_known",
        "helsinki": "none_known",
        "cork-hie": "none_known",
        "seizeit2": "none_known",
        "nmt-abnormal": "none_known",
        "sleep-edf": "none_known",
        "bcic-2a": "none_known",
        "bcic-2b": "none_known",
        "bnci-p300": "none_known",
        "ssvep-nakanishi": "none_known",
        "inner-speech": "none_known",
        "adftd": "none_known",
        "eegmat": "none_known",
        "things-eeg": "none_known",
        "mumtaz2016": "none_known",
        "hbn-128ch": "none_known",
        "kul-aad": "none_known",
    }

    def __init__(self, arm: str = "T", repo_dir: Optional[str] = None) -> None:
        if arm not in ("T", "O"):
            raise ValueError(f"arm must be 'T' (pretrained 19.3M) or 'O' (0-param operators), got {arm!r}")
        self.arm = arm
        self.name = "opview-v2-30k" if arm == "T" else "opview-operators"
        if arm == "O":
            self.pretraining_overlap = {k: "none_known" for k in self.pretraining_overlap}
        self.repo_dir = Path(repo_dir).expanduser() if repo_dir else None
        self.model: Optional[_OpViewBackbone] = None
        self.embed_dim: int = TOTAL_EMBED_DIM
        self._xyz_cache: Dict[Tuple[str, ...], torch.Tensor] = {}

    def load(self, ckpt_path: Optional[str], device: str) -> Tuple[nn.Module, int]:
        _ensure_opview_importable(self.repo_dir)
        if not ckpt_path or ckpt_path.startswith("hf://"):
            from huggingface_hub import snapshot_download

            repo_id = (ckpt_path or "hf://Anony-0x3f/opview-v2-30k").removeprefix("hf://")
            patterns = ["config.json", "*/config.json", "*/calibration.npz"]
            if self.arm == "T":
                patterns.append("*/model.safetensors")
            local_dir = Path(snapshot_download(repo_id=repo_id, allow_patterns=patterns))
        else:
            local_dir = Path(ckpt_path).expanduser()

        self.model = _OpViewBackbone(local_dir, arm=self.arm, device=device).to(device)
        return self.model, self.embed_dim

    def embed(
        self,
        x: torch.Tensor,
        ch_names: List[str],
        ch_xyz: torch.Tensor,
        sfreq: int,
    ) -> torch.Tensor:
        assert self.model is not None, "Call load() before embed()"
        # PigMark native amplitude_uv100 is uV / 100; restore microvolts for OpView operators.
        x_uv = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-20.0, 20.0) * 100.0
        key = tuple(ch_names)
        if key not in self._xyz_cache:
            self._xyz_cache[key] = torch.from_numpy(_resolve_opview_xyz(ch_names, ch_xyz))
        xyz = self._xyz_cache[key].to(x_uv.device)
        return self.model(x_uv, xyz, sfreq=sfreq)

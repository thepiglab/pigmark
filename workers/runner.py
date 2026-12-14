"""PigMark v1.0 Adapter Runner (BF16/FP32, Track 1/2/3/4, class weighting, Attentive+SPD readout)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import random
import sys
import time

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    resource = None

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

# Allow running directly as `python workers/runner.py` from any working directory.
_WORKERS_DIR = Path(__file__).resolve().parent
if str(_WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKERS_DIR))

from adapters.base import EEGAdapter  # noqa: E402


class SignalBundleDataset(Dataset):
    def __init__(self, npy_path: Path, indices: list[int], labels: list[int]):
        self.npy_path = npy_path
        self.indices = indices
        self.labels = labels
        self.mmap = None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, offset: int):
        if self.mmap is None:
            self.mmap = np.load(self.npy_path, mmap_mode="r", allow_pickle=False)
        idx = self.indices[offset]
        return torch.from_numpy(self.mmap[idx].copy()), self.labels[idx], idx


class AttentiveSPDHead(nn.Module):
    """Track 2 (`frozen_rich`): 2-layer Attentive Pool + Log-Euclidean diagonal SPD feature readout."""

    def __init__(self, embed_dim: int, n_classes: int, hidden: int = 256):
        super().__init__()
        self.attn = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, N_tokens, D] or [B, D]
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(1)
        elif tokens.ndim == 4:
            tokens = tokens.flatten(1, 2)
        weights = torch.softmax(self.attn(tokens), dim=1)
        pooled = (tokens * weights).sum(dim=1)
        centered = tokens - pooled.unsqueeze(1)
        log_var = torch.log(centered.pow(2).mean(dim=1).clamp_min(1e-5))
        return self.classifier(torch.cat([pooled, log_var], dim=-1))


def load_adapter(script_path: Path) -> EEGAdapter:
    script_path = script_path.resolve()
    for candidate in (script_path.parent, script_path.parent.parent):
        if str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    is_builtin = script_path.parent == (_WORKERS_DIR / "adapters")
    mod_name = f"adapters.{script_path.stem}" if is_builtin else "pigmark_user_adapter"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load adapter module from {script_path}")
    module = importlib.util.module_from_spec(spec)
    if is_builtin:
        module.__package__ = "adapters"
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    if hasattr(module, "create_adapter"):
        return module.create_adapter()
    for obj in vars(module).values():
        if isinstance(obj, type) and issubclass(obj, EEGAdapter) and obj is not EEGAdapter:
            return obj()
    for obj in vars(module).values():
        if isinstance(obj, type) and hasattr(obj, "load") and hasattr(obj, "embed"):
            return obj()
    raise RuntimeError(f"No EEGAdapter subclass or create_adapter() found in {script_path}")


def select_signals_path(bundle: Path, metadata: dict, native_view: str) -> Path:
    if native_view == "recording_zscore":
        reve_path = bundle / "reve" / "signals.npy"
        if reve_path.is_file():
            # Fast metadata check (avoid re-hashing multi-GB files per trial).
            reve_meta = metadata.get("preprocessing", {}).get("reve")
            if isinstance(reve_meta, dict) and "bytes" in reve_meta:
                if reve_path.stat().st_size != int(reve_meta["bytes"]):
                    raise ValueError(f"reve/signals.npy size changed in {bundle}")
            return reve_path
    return bundle / "signals.npy"


def pool_tokens(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.ndim == 4:
        return tokens.mean(dim=(1, 2))
    if tokens.ndim == 3:
        return tokens.mean(dim=1)
    return tokens


def class_weights(train_indices: list[int], labels: list[int], n_classes: int, device: torch.device):
    counts = [0] * n_classes
    for idx in train_indices:
        counts[labels[idx]] += 1
    total = len(train_indices)
    return torch.tensor([total / (n_classes * max(c, 1)) for c in counts], dtype=torch.float32, device=device)


def balanced_accuracy(preds: list[int], actual: list[int], n_classes: int) -> float:
    hits = [0] * n_classes
    counts = [0] * n_classes
    for p, y in zip(preds, actual, strict=True):
        hits[y] += int(p == y)
        counts[y] += 1
    return sum(h / max(c, 1) for h, c in zip(hits, counts, strict=True)) / n_classes


def _peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (normalized across macOS bytes vs Linux KiB)."""
    if resource is None:
        return 0.0
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _cuda_sync(device: torch.device, cuda: bool) -> None:
    if cuda:
        torch.cuda.synchronize(device)


def _reset_cuda_peaks(device: torch.device, cuda: bool) -> None:
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _read_cuda_peaks_mb(device: torch.device, cuda: bool) -> tuple[float, float]:
    if not cuda:
        return 0.0, 0.0
    torch.cuda.synchronize(device)
    alloc_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    reserved_mb = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    return float(alloc_mb), float(reserved_mb)


def _count_params(modules: list[nn.Module | None], trainable_only: bool = False) -> int:
    seen: set[int] = set()
    total = 0
    for mod in modules:
        if mod is None or not isinstance(mod, nn.Module):
            continue
        for param in mod.parameters():
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            if not trainable_only or param.requires_grad:
                total += int(param.numel())
    return total


def _checkpoint_disk_mb(ckpt: str | None) -> float | None:
    if not ckpt:
        return None
    path = Path(ckpt)
    if not path.exists():
        return None
    if path.is_file():
        return round(path.stat().st_size / (1024.0 * 1024.0), 3)
    if path.is_dir():
        total_bytes = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return round(total_bytes / (1024.0 * 1024.0), 3)
    return None


def run(adapter_path: Path, request_path: Path, result_path: Path) -> None:
    trial_t0 = time.perf_counter()
    request = json.loads(request_path.read_text())
    trial = request["trial"]
    spec = trial["spec"]
    partition = request["partition"]
    args = spec["training"]
    seed = int(spec["seed"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device(request["device"])
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    gpu_name = str(torch.cuda.get_device_name(device)) if cuda else "cpu"
    precision = args.get("precision") or ("bf16" if cuda else "fp32")
    use_bf16 = precision == "bf16" and cuda
    if use_bf16:
        torch.set_float32_matmul_precision("high")

    bundle = Path(request["dataset"]["bundle"])
    metadata = json.loads((bundle / "dataset.json").read_text())
    labels = [int(row["label"]) for row in metadata["samples"]]
    n_classes = len(metadata["classes"])
    ch_names = list(metadata["channels"])
    sfreq = int(metadata["sfreq"])
    ch_xyz_raw = metadata.get("channel_positions_xyz")
    ch_xyz = (
        torch.tensor(ch_xyz_raw, dtype=torch.float32, device=device)
        if ch_xyz_raw is not None
        else torch.zeros((len(ch_names), 3), dtype=torch.float32, device=device)
    )

    peak_vram_mb = 0.0
    peak_vram_reserved_mb = 0.0

    # Phase 1: Adapter + backbone + checkpoint load.
    _reset_cuda_peaks(device, cuda)
    t_load0 = time.perf_counter()
    adapter = load_adapter(adapter_path)
    native_view = getattr(adapter, "native_view", "amplitude_uv100")
    signals_path = select_signals_path(bundle, metadata, native_view)
    ckpt = spec["checkpoint"]["path"] if spec.get("checkpoint") else None
    model, embed_dim = adapter.load(ckpt, str(device))
    model = model.to(device)

    adaptation = spec["adaptation"]
    is_frozen = adaptation in ("frozen_backbone", "frozen_linear", "frozen_rich", "deploy_stream")
    if is_frozen:
        model.requires_grad_(False)
        model.eval()

    head: nn.Module = (
        AttentiveSPDHead(embed_dim, n_classes).to(device)
        if adaptation == "frozen_rich"
        else nn.Linear(embed_dim, n_classes).to(device)
    )
    _cuda_sync(device, cuda)
    load_time_s = time.perf_counter() - t_load0
    load_alloc_mb, load_res_mb = _read_cuda_peaks_mb(device, cuda)
    peak_vram_mb = max(peak_vram_mb, load_alloc_mb)
    peak_vram_reserved_mb = max(peak_vram_reserved_mb, load_res_mb)

    n_times = (
        int(metadata["n_times"])
        if "n_times" in metadata
        else int(np.load(signals_path, mmap_mode="r", allow_pickle=False).shape[-1])
    )
    window_sec = float(n_times) / float(sfreq) if sfreq > 0 else 0.0
    n_train_windows = len(partition["train"])
    n_val_windows = len(partition["validation"])
    n_test_windows = len(partition["test"])

    def make_loader(rows: list[int], shuffle: bool) -> DataLoader:
        gen = torch.Generator().manual_seed(seed)
        return DataLoader(
            SignalBundleDataset(signals_path, rows, labels),
            batch_size=int(args["batch_size"]),
            shuffle=shuffle,
            generator=gen,
            num_workers=int(args["loader_workers"]),
            pin_memory=cuda,
        )

    def extract_split(rows: list[int], keep_tokens: bool):
        loader = make_loader(rows, shuffle=False)
        feats, ys, idxs = [], [], []
        _reset_cuda_peaks(device, cuda)
        t0 = time.perf_counter()
        with torch.no_grad():
            for x, y, idx in loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    tok = adapter.embed(x, ch_names, ch_xyz, sfreq)
                feat = tok.float() if keep_tokens else pool_tokens(tok).float()
                feats.append(feat.cpu())
                ys.append(y)
                idxs.append(idx)
        _cuda_sync(device, cuda)
        elapsed_s = time.perf_counter() - t0
        alloc_mb, reserved_mb = _read_cuda_peaks_mb(device, cuda)
        return torch.cat(feats), torch.cat(ys), torch.cat(idxs), elapsed_s, alloc_mb, reserved_mb

    weight = (
        class_weights(partition["train"], labels, n_classes, device)
        if args.get("class_weighting") == "balanced"
        else None
    )
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    extract_time_s = 0.0
    te_extract_s = 0.0

    # Phase 2: Frozen feature extraction (0.0s for end-to-end finetuning).
    if is_frozen:
        keep_tokens = adaptation == "frozen_rich"
        tr_x, tr_y, tr_i, tr_sec, tr_alloc, tr_res = extract_split(partition["train"], keep_tokens)
        va_x, va_y, va_i, va_sec, va_alloc, va_res = extract_split(partition["validation"], keep_tokens)
        te_x, te_y, te_i, te_extract_s, te_alloc, te_res = extract_split(partition["test"], keep_tokens)
        extract_time_s = tr_sec + va_sec
        peak_vram_mb = max(peak_vram_mb, tr_alloc, va_alloc, te_alloc)
        peak_vram_reserved_mb = max(peak_vram_reserved_mb, tr_res, va_res, te_res)

        tr_loader = DataLoader(TensorDataset(tr_x, tr_y, tr_i), batch_size=int(args["batch_size"]), shuffle=True)
        va_loader = DataLoader(TensorDataset(va_x, va_y, va_i), batch_size=int(args["batch_size"]), shuffle=False)
        te_loader = DataLoader(TensorDataset(te_x, te_y, te_i), batch_size=int(args["batch_size"]), shuffle=False)
        trainable = head
    else:
        tr_loader = make_loader(partition["train"], shuffle=True)
        va_loader = make_loader(partition["validation"], shuffle=False)
        te_loader = make_loader(partition["test"], shuffle=False)
        trainable = nn.ModuleDict({"backbone": model, "head": head})

    optimizer = torch.optim.AdamW(
        (p for p in trainable.parameters() if p.requires_grad),
        lr=float(args["learning_rate"]),
        weight_decay=float(args["weight_decay"]),
    )
    epochs = int(args["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    patience = int(args.get("patience", 0))
    best_score = -math.inf
    best_epoch = 0
    best_state = None

    def forward_batch(batch_x: torch.Tensor) -> torch.Tensor:
        if is_frozen:
            return head(batch_x)
        tok = adapter.embed(batch_x, ch_names, ch_xyz, sfreq)
        return head(pool_tokens(tok))

    def forward_raw_window(raw_x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            tok = adapter.embed(raw_x, ch_names, ch_xyz, sfreq)
            if not is_frozen:
                return head(pool_tokens(tok)).float()
        feat = tok.float() if adaptation == "frozen_rich" else pool_tokens(tok).float()
        return head(feat.to(device)).float()

    # Phase 3: Training loop.
    _reset_cuda_peaks(device, cuda)
    t_train0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        trainable.train()
        for bx, by, _ in tr_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16 and not is_frozen):
                logits = forward_batch(bx)
                loss = loss_fn(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

        trainable.eval()
        val_preds, val_true = [], []
        with torch.inference_mode():
            for bx, by, _ in va_loader:
                bx = bx.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16 and not is_frozen):
                    logits = forward_batch(bx).float()
                val_preds.extend(logits.argmax(dim=1).cpu().tolist())
                val_true.extend(by.tolist())
        score = balanced_accuracy(val_preds, val_true, n_classes)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in trainable.state_dict().items()}
        if patience and epoch - best_epoch >= patience:
            break

    if best_state is not None:
        trainable.load_state_dict(best_state)
    _cuda_sync(device, cuda)
    train_time_s = time.perf_counter() - t_train0
    train_alloc_mb, train_res_mb = _read_cuda_peaks_mb(device, cuda)
    peak_vram_mb = max(peak_vram_mb, train_alloc_mb)
    peak_vram_reserved_mb = max(peak_vram_reserved_mb, train_res_mb)

    # Phase 4: Test evaluation (batched throughput).
    trainable.eval()
    rows = []
    _reset_cuda_peaks(device, cuda)
    t_eval0 = time.perf_counter()
    with torch.inference_mode():
        for bx, _, bi in te_loader:
            bx = bx.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16 and not is_frozen):
                logits = forward_batch(bx).float()
            probs = torch.softmax(logits, dim=1).cpu().tolist()
            preds = logits.argmax(dim=1).cpu().tolist()
            for idx, cls_id, prob in zip(bi.tolist(), preds, probs, strict=True):
                rows.append({"index": idx, "class": cls_id, "probs": prob})
    _cuda_sync(device, cuda)
    eval_loop_s = time.perf_counter() - t_eval0
    eval_alloc_mb, eval_res_mb = _read_cuda_peaks_mb(device, cuda)
    peak_vram_mb = max(peak_vram_mb, eval_alloc_mb)
    peak_vram_reserved_mb = max(peak_vram_reserved_mb, eval_res_mb)

    eval_time_s = (te_extract_s + eval_loop_s) if is_frozen else eval_loop_s
    latency_ms = (eval_time_s * 1000.0 / max(len(rows), 1)) if eval_time_s > 0.0 else 0.0
    throughput_windows_per_s = (len(rows) / eval_time_s) if eval_time_s > 0.0 and rows else 0.0
    throughput_eeg_hours_per_gpu_min = throughput_windows_per_s * window_sec * 60.0 / 3600.0

    # Phase 5: Real-time streaming batch_size=1 latency benchmark (2 warmup + 10 timed = 12 passes).
    _reset_cuda_peaks(device, cuda)
    b1_latencies_ms: list[float] = []
    if partition["test"]:
        mmap = np.load(signals_path, mmap_mode="r", allow_pickle=False)
        sample_x = torch.from_numpy(np.array(mmap[partition["test"][0]], copy=True)).unsqueeze(0).to(device)
        model.eval()
        active_mod = getattr(adapter, "model", None)
        if isinstance(active_mod, nn.Module):
            active_mod.eval()
        head.eval()
        with torch.no_grad():
            for step in range(12):
                _cuda_sync(device, cuda)
                t_b1 = time.perf_counter()
                _ = forward_raw_window(sample_x)
                _cuda_sync(device, cuda)
                dt_ms = (time.perf_counter() - t_b1) * 1000.0
                if step >= 2:
                    b1_latencies_ms.append(dt_ms)
    b1_alloc_mb, b1_res_mb = _read_cuda_peaks_mb(device, cuda)
    peak_vram_mb = max(peak_vram_mb, b1_alloc_mb)
    peak_vram_reserved_mb = max(peak_vram_reserved_mb, b1_res_mb)

    infer_latency_ms_batch1_p50 = float(np.percentile(b1_latencies_ms, 50)) if b1_latencies_ms else 0.0
    infer_latency_ms_batch1_p95 = float(np.percentile(b1_latencies_ms, 95)) if b1_latencies_ms else 0.0

    active_backbone = getattr(adapter, "model", None)
    backbone_modules: list[nn.Module | None] = [model]
    if isinstance(active_backbone, nn.Module) and active_backbone is not model:
        backbone_modules.append(active_backbone)
    param_count_total = _count_params([*backbone_modules, head], trainable_only=False)
    if is_frozen:
        param_count_trainable = _count_params([head], trainable_only=True)
    else:
        param_count_trainable = _count_params([*backbone_modules, head], trainable_only=True)

    ckpt_for_size = ckpt or (str(getattr(adapter, "ckpt_path")) if getattr(adapter, "ckpt_path", None) else None)
    model_disk_mb = _checkpoint_disk_mb(ckpt_for_size)

    peak_rss_mb = _peak_rss_mb()
    wall_time_s = time.perf_counter() - trial_t0
    val_bacc = best_score if math.isfinite(best_score) else 0.0

    profile: dict[str, object] = {
        "wall_time_s": round(wall_time_s, 4),
        "load_time_s": round(load_time_s, 4),
        "extract_time_s": round(extract_time_s, 4),
        "train_time_s": round(train_time_s, 4),
        "eval_time_s": round(eval_time_s, 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "peak_vram_reserved_mb": round(peak_vram_reserved_mb, 2),
        "peak_rss_mb": round(peak_rss_mb, 2),
        "latency_ms_per_window": round(latency_ms, 4),
        "infer_latency_ms_batch1_p50": round(infer_latency_ms_batch1_p50, 4),
        "infer_latency_ms_batch1_p95": round(infer_latency_ms_batch1_p95, 4),
        "throughput_windows_per_s": round(throughput_windows_per_s, 3),
        "throughput_eeg_hours_per_gpu_min": round(throughput_eeg_hours_per_gpu_min, 4),
        "param_count_total": int(param_count_total),
        "param_count_trainable": int(param_count_trainable),
        "n_channels": int(len(ch_names)),
        "window_sec": round(window_sec, 4),
        "n_train_windows": int(n_train_windows),
        "n_val_windows": int(n_val_windows),
        "n_test_windows": int(n_test_windows),
        "gpu_name": gpu_name,
    }
    if model_disk_mb is not None:
        profile["model_disk_mb"] = model_disk_mb

    result_metadata: dict[str, object] = {
        "adapter": getattr(adapter, "name", adapter_path.stem),
        "native_view": native_view,
        "adaptation": adaptation,
        "precision": precision,
        "best_epoch": best_epoch,
        "validation_balanced_accuracy": val_bacc,
        **profile,
        "profile": dict(profile),
    }

    result_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "trial_id": trial["id"],
                "predictions": rows,
                "metadata": result_metadata,
            },
            allow_nan=False,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("request_path", type=Path)
    parser.add_argument("result_path", type=Path)
    args = parser.parse_args()
    run(args.adapter, args.request_path, args.result_path)


if __name__ == "__main__":
    main()

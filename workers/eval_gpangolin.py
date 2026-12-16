#!/usr/bin/env python3
"""Multi-model GPU benchmark harness for KAIST / g.tec g.Pangolin 256-ch uHD EEG Finger Decoding.

Supports BOTH:
  - A pure-Rust `pigmark prepare-gpangolin` bundle (`--bundle /path/to/bundle`)
  - The cleaned private HuggingFace dataset (`--hf-dataset <org>/gpangolin-uhd-eeg-256ch-clean`)

Evaluates all models under identical zero-leakage splits:
  - Within-Subject 10-Fold Leave-One-Run-Out CV (5 subjects x 10 runs = 50 folds):
      * 5-Class Finger Classification (Thumb/Index/Middle/Ring/Little; Bal. Acc, Macro-F1, OVR AUROC)
      * All 10 Pairwise Finger Pairs (direct apples-to-apples comparison to Lee et al. 2022: 64.8 +/- 6.3%)
  - Optional Spatial-Density Scaling Sweep (`--density-sweep 16,32,64,128,256`) using
    deterministic 3D Farthest-Point Sampling on the MNI electrode grid.

Models supported (`--models`):
  lee2022_svm, multiband_dsp, piglet_peeg, smol_peeg, mid_peeg_67m,
  universal_brain_base, reve_base, reve_large
"""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FINGER_NAMES = ["Thumb", "Index", "Middle", "Ring", "Little"]
ALL_PAIRS = list(itertools.combinations(range(5), 2))
C_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]


def farthest_point_subset_np(pos_mm: np.ndarray, k: int) -> np.ndarray:
    n = len(pos_mm)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    centroid = pos_mm.mean(axis=0, keepdims=True)
    seed = int(np.argmin(np.sum((pos_mm - centroid) ** 2, axis=1)))
    chosen = [seed]
    min_d2 = np.sum((pos_mm - pos_mm[seed : seed + 1]) ** 2, axis=1)
    while len(chosen) < k:
        nxt = int(np.argmax(min_d2))
        chosen.append(nxt)
        d2 = np.sum((pos_mm - pos_mm[nxt : nxt + 1]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return np.sort(np.asarray(chosen, dtype=np.int64))


def load_from_pigmark_bundle(bundle_dir: Path) -> dict:
    """Load multi-view arrays + per-subject MNI coordinates from `pigmark prepare-gpangolin`."""
    meta = json.loads((bundle_dir / "dataset.json").read_text())
    X_uv100 = np.load(bundle_dir / "signals.npy", mmap_mode="r")
    X_reve = np.load(bundle_dir / "reve" / "signals.npy", mmap_mode="r") if (bundle_dir / "reve" / "signals.npy").exists() else None
    X_ubm = np.load(bundle_dir / "ubm" / "signals.npy", mmap_mode="r") if (bundle_dir / "ubm" / "signals.npy").exists() else None
    X_uv = np.load(bundle_dir / "uv" / "signals.npy", mmap_mode="r") if (bundle_dir / "uv" / "signals.npy").exists() else None

    samples = meta["samples"]
    sfreq = int(meta["sfreq"])
    pre_s = float(meta.get("preprocessing", {}).get("pre_cue_sec", 0.0))
    pre_n = int(round(pre_s * sfreq))

    subjects = {}
    subj_meta_by_id = {s["subject"]: s for s in meta["subjects_meta"]}
    for sid, sm in subj_meta_by_id.items():
        idxs = np.array([i for i, smp in enumerate(samples) if smp["subject"] == sid], dtype=np.int64)
        y = np.array([samples[i]["label"] for i in idxs], dtype=np.int64)
        runs = np.array([int(samples[i]["run"].split("-")[-1]) - 1 for i in idxs], dtype=np.int64)
        uv100_s = np.asarray(X_uv100[idxs], dtype=np.float32)
        uv_s = np.asarray(X_uv[idxs], dtype=np.float32) if X_uv is not None else (uv100_s * 100.0)
        reve_s = np.asarray(X_reve[idxs], dtype=np.float32) if X_reve is not None else None
        ubm_s = np.asarray(X_ubm[idxs], dtype=np.float32) if X_ubm is not None else None
        pos_mm = np.asarray(sm["pos_mni_mm"], dtype=np.float32)
        pos_m = np.asarray(sm["pos_mni_m"], dtype=np.float32)
        pos_unit = np.asarray(sm["pos_unit_ras"], dtype=np.float32)
        subsets = {int(k): np.asarray(v, dtype=np.int64) for k, v in sm["spatial_density_subsets"].items()}
        subjects[sid] = {
            "X_uv": uv_s[:, :, pre_n:],
            "X_uv_full": uv_s,
            "X_uv100": uv100_s[:, :, pre_n:],
            "X_reve": reve_s[:, :, pre_n:] if reve_s is not None else None,
            "X_ubm": ubm_s[:, :, pre_n:] if ubm_s is not None else None,
            "y": y,
            "runs": runs,
            "pos_mni_mm": pos_mm,
            "pos_mni_m": pos_m,
            "pos_unit_ras": pos_unit,
            "subsets": subsets,
            "handedness": sm["handedness"],
            "pre_n": pre_n,
        }
    return {"sfreq": sfreq, "subjects": subjects}


def load_from_hf_dataset(repo_id: str, cache_dir: Path) -> dict:
    """Load cleaned 200 Hz shards from a HuggingFace dataset repo."""
    from huggingface_hub import snapshot_download

    local_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(cache_dir),
            token=os.environ.get("HF_TOKEN"),
        )
    )
    meta = json.loads((local_dir / "metadata.json").read_text())
    sfreq = int(meta["subjects"][0]["sfreq_hz"])
    pre_n = int(round(float(meta["subjects"][0]["pre_cue_s"]) * sfreq))

    subjects = {}
    for sm in meta["subjects"]:
        sid = sm["subject"]
        d = np.load(local_dir / f"{sid}_clean_200hz.npz")
        X_uv_full = d["X_uv"].astype(np.float32)  # (N, 256, 1200)
        y = d["y"].astype(np.int64)
        runs = d["runs"].astype(np.int64)
        run_mean = d["run_mean"].astype(np.float32)  # (10, 256)
        run_std = d["run_std"].astype(np.float32)
        run_med = d["run_median"].astype(np.float32)
        run_iqr = d["run_iqr"].astype(np.float32)

        X_task_uv = X_uv_full[:, :, pre_n:]  # (N, 256, 1000) = 5.0 s extension window
        X_uv100 = np.clip(X_task_uv / 100.0, -20.0, 20.0).astype(np.float32)
        X_reve = np.clip((X_task_uv - run_mean[runs, :, None]) / run_std[runs, :, None], -15.0, 15.0).astype(np.float32)
        X_ubm = np.clip((X_task_uv - run_med[runs, :, None]) / run_iqr[runs, :, None], -20.0, 20.0).astype(np.float32)
        pos_mm = d["pos_mni_mm"].astype(np.float32)
        subsets = {k: farthest_point_subset_np(pos_mm, k) for k in (16, 32, 64, 128, 256)}
        subjects[sid] = {
            "X_uv": X_task_uv,
            "X_uv_full": X_uv_full,
            "X_uv100": X_uv100,
            "X_reve": X_reve,
            "X_ubm": X_ubm,
            "y": y,
            "runs": runs,
            "pos_mni_mm": pos_mm,
            "pos_mni_m": d["pos_mni_m"].astype(np.float32),
            "pos_unit_ras": d["pos_unit_ras"].astype(np.float32),
            "subsets": subsets,
            "handedness": sm["handedness"],
            "pre_n": pre_n,
        }
    return {"sfreq": sfreq, "subjects": subjects}


# ---------------------------------------------------------------------------
# Feature Extractors (Classical DSP + 3D-Coordinate Foundation Models)
# ---------------------------------------------------------------------------

def extract_bandpower_features(X_uv: np.ndarray, sfreq: int, bands: Sequence[Tuple[float, float]]) -> np.ndarray:
    """Welch/FFT log-bandpower per channel and frequency band -> `[N, C * len(bands)]`."""
    N, C, T = X_uv.shape
    freqs = np.fft.rfftfreq(T, d=1.0 / sfreq)
    win = np.hanning(T).astype(np.float32)[None, None, :]
    spec = np.abs(np.fft.rfft(X_uv * win, axis=-1)) ** 2
    feats = []
    for lo, hi in bands:
        m = (freqs >= lo) & (freqs <= hi)
        bp = np.log(np.maximum(spec[:, :, m].mean(axis=-1), 1e-10))
        feats.append(bp)
    return np.concatenate(feats, axis=1).astype(np.float32)


def load_peeg_from_hf_npz(repo_id: str, npz_name: str, device: str):
    """Reconstruct exact trainable PyTorch `PEEGDistillModel` or `SRPEEGv95FastModel` from HF `_f16.npz`."""
    import torch
    from huggingface_hub import hf_hub_download

    npz_path = hf_hub_download(repo_id=repo_id, filename=npz_name, token=os.environ.get("HF_TOKEN"))
    z = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    arch = meta["arch"]

    if arch == "distill_v10":
        from eegfm.distill.peeg_distill_model import PEEGDistillConfig, PEEGDistillModel

        cfg = PEEGDistillConfig.from_dict(meta)
        model = PEEGDistillModel(cfg, spd_backend="f32_fused")
        pw_keys = {
            "stem.fast_pw.weight",
            "stem.mid_pw.weight",
            "stem.down1_pw.weight",
            "stem.down2_pw.weight",
            "spec_branch.spec_conv.3.weight",
        }
        sd = model.state_dict()
        loaded = 0
        for k in list(sd.keys()):
            if k in z.files:
                arr = np.asarray(z[k], dtype=np.float32)
                target_shape = tuple(sd[k].shape)
                if tuple(arr.shape) != target_shape:
                    if arr.size == sd[k].numel():
                        arr = arr.reshape(target_shape)
                    else:
                        raise RuntimeError(f"Shape mismatch for {k}: npz {arr.shape} vs model {target_shape}")
                sd[k] = torch.from_numpy(arr).to(sd[k].dtype)
                loaded += 1
        model.load_state_dict(sd, strict=True)
        model = model.to(device).eval()
        return model, arch, meta

    if arch in ("sr_v95", "sr_v95_dual"):
        from eegfm.config import ModelConfig
        from eegfm.v8.titans.titans_icu_model import PEEGTitansICUEncoder
        from eegfm.v9.fast_spd_v95 import SRPEEGv95FastModel

        bb_meta = json.loads(str(z["backbone_meta"]))
        mcfg_fields = set(ModelConfig.__dataclass_fields__.keys())
        cfg_kwargs = {}
        for src in (bb_meta, bb_meta.get("model_config", {})):
            if isinstance(src, dict):
                for k, v in src.items():
                    if k in mcfg_fields:
                        cfg_kwargs[k] = v
        mcfg = ModelConfig(**cfg_kwargs)
        d_model = int(meta["d_model"])
        mlp_ratio = float(bb_meta["mlp_hidden"]) / float(d_model)
        bb = PEEGTitansICUEncoder(
            mcfg,
            mae=False,
            n_latents=int(bb_meta["n_latents"]),
            local_window=int(bb_meta["local_window"]),
            gdn_chunk_size=int(bb_meta.get("gdn_chunk_size", 32)),
            ttt_chunk_size=int(bb_meta.get("ttt_chunk_size", 64)),
            mlp_ratio=mlp_ratio,
            surprise_kappa=float(bb_meta.get("surprise_kappa", 1.25)),
            trust_radius=float(bb_meta.get("trust_radius", 1.25)),
            freeze_on_surprise=bool(bb_meta.get("freeze_on_surprise", True)),
            elastic_anchor=bool(bb_meta.get("elastic_anchor", True)),
        )
        model = SRPEEGv95FastModel(
            backbone=bb,
            d_model=d_model,
            k_virtual=int(meta["k_virtual"]),
            n_queries=int(meta["n_queries"]),
            n_heads=int(meta["n_heads"]),
            fs=float(meta["fs"]),
            spd_backend="f32_fused",
        )
        sd = model.state_dict()
        for k in list(sd.keys()):
            if k in z.files:
                arr = np.asarray(z[k], dtype=np.float32)
                target_shape = tuple(sd[k].shape)
                if tuple(arr.shape) != target_shape:
                    if arr.size == sd[k].numel():
                        arr = arr.reshape(target_shape)
                    else:
                        raise RuntimeError(f"Shape mismatch for {k}: npz {arr.shape} vs model {target_shape}")
                sd[k] = torch.from_numpy(arr).to(sd[k].dtype)
        model.load_state_dict(sd, strict=True)
        model = model.to(device).eval()
        return model, arch, meta

    raise ValueError(f"Unsupported pEEG npz arch: {arch}")


def extract_peeg_embeddings(
    model,
    X_uv100: np.ndarray,
    pos_mni_mm: np.ndarray,
    device: str,
    batch_size: int = 8,
) -> np.ndarray:
    import torch

    N, C, T = X_uv100.shape
    # pEEG ElectrodePE6D uses MNE standard_1005 / 0.1 (~10 cm decimetre units, RAS)
    pos_dm = (pos_mni_mm / 100.0).astype(np.float32)
    coords6 = np.concatenate([pos_dm, np.zeros_like(pos_dm)], axis=-1).astype(np.float32)
    coords_t = torch.from_numpy(coords6).to(device)
    ch_ids = torch.zeros((1, C), dtype=torch.long, device=device)  # unknown IDs -> forces 6D coord path
    use_bf16 = ("cuda" in device) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    outs = []
    i = 0
    bs = batch_size
    with torch.no_grad():
        while i < N:
            try:
                with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    xb = torch.from_numpy(X_uv100[i : i + bs]).to(device)
                    B = xb.shape[0]
                    cb = coords_t.unsqueeze(0).expand(B, -1, -1)
                    chb = ch_ids.expand(B, -1)
                    zb = model(xb, ch=chb, ch_coords=cb)
                outs.append(zb.float().cpu().numpy())
                i += bs
            except torch.cuda.OutOfMemoryError:
                if bs <= 1:
                    raise
                bs = max(1, bs // 2)
                torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


def extract_ubm_embeddings(
    X_ubm: np.ndarray,
    pos_mni_m: np.ndarray,
    device: str,
    size: str = "base",
    batch_size: int = 4,
    _cache: dict = {},
) -> np.ndarray:
    import torch
    from universal_brain import load_encoder  # type: ignore

    if size not in _cache:
        enc = load_encoder(size, device="eeg", progress=False).to(device).eval()
        _cache[size] = enc
    enc = _cache[size]
    N, C, T = X_ubm.shape
    pos_t = torch.from_numpy(pos_mni_m.astype(np.float32)).to(device)
    outs = []
    with torch.no_grad():
        for i in range(0, N, batch_size):
            xb = torch.from_numpy(X_ubm[i : i + batch_size]).to(device)
            B = xb.shape[0]
            pb = pos_t.unsqueeze(0).expand(B, -1, -1)
            tok = enc(x=xb, channel_positions=pb)
            if isinstance(tok, dict):
                tok = tok.get("tokens", tok.get("features", next(iter(tok.values()))))
            z = tok.mean(dim=1) if tok.ndim == 3 else tok.mean(dim=(1, 2))
            outs.append(z.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def extract_reve_embeddings(
    X_reve: np.ndarray,
    pos_mni_m: np.ndarray,
    sfreq: int,
    device: str,
    repo_id: str = "brain-bzh/reve-base",
    batch_size: int = 8,
    _cache: dict = {},
) -> np.ndarray:
    import torch
    from transformers import AutoModel

    if repo_id not in _cache:
        enc = AutoModel.from_pretrained(repo_id, trust_remote_code=True, token=os.environ.get("HF_TOKEN")).to(device).eval()
        _cache[repo_id] = enc
    enc = _cache[repo_id]
    N, C, T = X_reve.shape
    pos_t = torch.from_numpy(pos_mni_m.astype(np.float32)).to(device)
    use_bf16 = ("cuda" in device) and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    outs = []
    i = 0
    bs = batch_size
    with torch.no_grad():
        while i < N:
            try:
                with torch.amp.autocast(device_type="cuda" if "cuda" in device else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    xb = torch.from_numpy(X_reve[i : i + bs]).to(device)
                    B = xb.shape[0]
                    pb = pos_t.unsqueeze(0).expand(B, -1, -1)
                    tok = enc(xb, pb)
                    if isinstance(tok, dict):
                        tok = tok.get("last_hidden_state", tok.get("features", next(iter(tok.values()))))
                    if tok.ndim == 4 and hasattr(enc, "attention_pooling"):
                        z = enc.attention_pooling(tok)
                    else:
                        z = tok.mean(dim=(1, 2)) if tok.ndim == 4 else tok.mean(dim=1)
                outs.append(z.float().cpu().numpy())
                i += bs
            except torch.cuda.OutOfMemoryError:
                if bs <= 1:
                    raise
                bs = max(1, bs // 2)
                torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# Strict Zero-Leakage 10-Fold Within-Subject Leave-One-Run-Out Evaluation
# ---------------------------------------------------------------------------

def eval_loro_linear(
    Z: np.ndarray,
    y: np.ndarray,
    runs: np.ndarray,
    clf_kind: str = "logreg",
) -> dict:
    """Evaluate 5-class AND all 10 pairwise finger pairs via 10-fold Leave-One-Run-Out CV."""
    uniq_runs = sorted(np.unique(runs).tolist())
    y_true_all, y_pred_all, prob_all = [], [], []
    pair_accs = {f"{FINGER_NAMES[a]}_vs_{FINGER_NAMES[b]}": [] for a, b in ALL_PAIRS}

    for test_r in uniq_runs:
        tr = runs != test_r
        te = runs == test_r
        Ztr, ytr = Z[tr], y[tr]
        Zte, yte = Z[te], y[te]

        # Inner run-grouped C selection on training runs only
        inner_runs = [r for r in uniq_runs if r != test_r]
        val_r = inner_runs[-1]
        itr = runs[tr] != val_r
        ival = runs[tr] == val_r

        best_c, best_sc = 1.0, -1.0
        for c_val in C_GRID:
            if clf_kind == "svm":
                pipe = make_pipeline(StandardScaler(), SVC(kernel="linear", C=c_val))
            else:
                pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c_val, max_iter=1000))
            pipe.fit(Ztr[itr], ytr[itr])
            sc = balanced_accuracy_score(ytr[ival], pipe.predict(Ztr[ival]))
            if sc > best_sc:
                best_sc = sc
                best_c = c_val

        if clf_kind == "svm":
            pipe = make_pipeline(StandardScaler(), SVC(kernel="linear", C=best_c, probability=True))
            pipe.fit(Ztr, ytr)
            yp = pipe.predict(Zte)
            pr = pipe.predict_proba(Zte)
        else:
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=1000))
            pipe.fit(Ztr, ytr)
            yp = pipe.predict(Zte)
            pr = pipe.predict_proba(Zte)

        y_true_all.append(yte)
        y_pred_all.append(yp)
        prob_all.append(pr)

        # Pairwise binary classification (exact match to Lee et al. 2022 10-pair protocol)
        for a, b in ALL_PAIRS:
            m_tr = (ytr == a) | (ytr == b)
            m_te = (yte == a) | (yte == b)
            if m_te.sum() == 0:
                continue
            if clf_kind == "svm":
                bp = make_pipeline(StandardScaler(), SVC(kernel="linear", C=best_c))
            else:
                bp = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=1000))
            bp.fit(Ztr[m_tr], (ytr[m_tr] == b).astype(np.int64))
            acc_ab = balanced_accuracy_score((yte[m_te] == b).astype(np.int64), bp.predict(Zte[m_te]))
            pair_accs[f"{FINGER_NAMES[a]}_vs_{FINGER_NAMES[b]}"].append(float(acc_ab))

    yt = np.concatenate(y_true_all)
    yp = np.concatenate(y_pred_all)
    pr = np.concatenate(prob_all)
    bacc_5 = float(balanced_accuracy_score(yt, yp))
    f1_5 = float(f1_score(yt, yp, average="macro"))
    try:
        auroc_5 = float(roc_auc_score(yt, pr, multi_class="ovr", average="macro"))
    except Exception:
        auroc_5 = float("nan")
    pair_means = {k: float(np.mean(v)) for k, v in pair_accs.items() if v}
    mean_pair = float(np.mean(list(pair_means.values())))
    return {
        "bacc_5cls": bacc_5,
        "f1_5cls": f1_5,
        "auroc_5cls": auroc_5,
        "pairwise_mean": mean_pair,
        "pairwise_per_pair": pair_means,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src_g = ap.add_mutually_exclusive_group(required=True)
    src_g.add_argument("--bundle", type=Path, help="Path to pure-Rust `pigmark prepare-gpangolin` bundle dir")
    src_g.add_argument("--hf-dataset", type=str, help="HuggingFace dataset repo ID for cleaned 200 Hz shards")
    ap.add_argument("--peeg-hf-owner", type=str, default=os.environ.get("PEEG_HF_OWNER", "thepiglab"), help="HuggingFace org/user hosting pEEG _f16.npz bundles")
    ap.add_argument("--cache-dir", type=Path, default=Path("/content/gpangolin_hf_cache"))
    ap.add_argument(
        "--models",
        type=str,
        default="lee2022_svm,multiband_dsp,piglet_peeg,smol_peeg,mid_peeg_67m,universal_brain_base,reve_base",
    )
    ap.add_argument("--density-sweep", type=str, default="256", help="Comma-separated channel counts, e.g. 16,32,64,128,256")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, default=Path("gpangolin_results.json"))
    args = ap.parse_args()

    import torch

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    print(f"Device: {device} | Loading g.Pangolin data...", flush=True)
    data = load_from_pigmark_bundle(args.bundle) if args.bundle else load_from_hf_dataset(args.hf_dataset, args.cache_dir)
    sfreq = data["sfreq"]
    subjects = data["subjects"]
    print(f"Loaded {len(subjects)} subjects ({sum(len(s['y']) for s in subjects.values())} trials @ {sfreq} Hz)", flush=True)

    models_list = [m.strip() for m in args.models.split(",") if m.strip()]
    densities = [int(k.strip()) for k in args.density_sweep.split(",") if k.strip()]

    owner = args.peeg_hf_owner.strip("/")
    peeg_specs = {
        "piglet_peeg": (f"{owner}/piglet-pEEG", "piglet-peeg_f16.npz"),
        "smol_peeg": (f"{owner}/smol-pEEG", "smol-peeg_f16.npz"),
        "mid_peeg_67m": (f"{owner}/mid-pEEG-67M", "mid-peeg-67m_f16.npz"),
    }

    results = {"sfreq": sfreq, "densities": densities, "models": {}}

    for mname in models_list:
        t0 = time.time()
        print(f"\n=== Evaluating {mname} ===", flush=True)
        peeg_model = None
        if mname in peeg_specs:
            repo_id, fname = peeg_specs[mname]
            peeg_model, arch, _ = load_peeg_from_hf_npz(repo_id, fname, device=device)
            print(f"  Loaded {mname} ({arch}) from {repo_id}/{fname}", flush=True)

        results["models"][mname] = {}
        for k_ch in densities:
            per_subj = {}
            for sid, sd in subjects.items():
                ch_idx = sd["subsets"][k_ch]
                if mname == "lee2022_svm":
                    Z = extract_bandpower_features(sd["X_uv"][:, ch_idx, :], sfreq, [(8.0, 12.0), (13.0, 25.0)])
                    res = eval_loro_linear(Z, sd["y"], sd["runs"], clf_kind="svm")
                elif mname == "multiband_dsp":
                    Z = extract_bandpower_features(
                        sd["X_uv"][:, ch_idx, :], sfreq, [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 70.0)]
                    )
                    res = eval_loro_linear(Z, sd["y"], sd["runs"], clf_kind="logreg")
                elif mname in peeg_specs:
                    Z = extract_peeg_embeddings(peeg_model, sd["X_uv100"][:, ch_idx, :], sd["pos_mni_mm"][ch_idx], device=device)
                    res = eval_loro_linear(Z, sd["y"], sd["runs"], clf_kind="logreg")
                elif mname == "universal_brain_base":
                    Z = extract_ubm_embeddings(sd["X_ubm"][:, ch_idx, :], sd["pos_mni_m"][ch_idx], device=device)
                    res = eval_loro_linear(Z, sd["y"], sd["runs"], clf_kind="logreg")
                elif mname == "reve_base":
                    Z = extract_reve_embeddings(sd["X_reve"][:, ch_idx, :], sd["pos_mni_m"][ch_idx], sfreq, device=device, repo_id="brain-bzh/reve-base")
                    res = eval_loro_linear(Z, sd["y"], sd["runs"], clf_kind="logreg")
                elif mname == "reve_large":
                    Z = extract_reve_embeddings(sd["X_reve"][:, ch_idx, :], sd["pos_mni_m"][ch_idx], sfreq, device=device, repo_id="brain-bzh/reve-large")
                    res = eval_loro_linear(Z, sd["y"], sd["runs"], clf_kind="logreg")
                else:
                    raise ValueError(f"Unknown model {mname!r}")

                per_subj[sid] = res
                print(
                    f"  [{mname:20s} | {k_ch:3d}ch | {sid}] "
                    f"5-cls BalAcc={100*res['bacc_5cls']:5.2f}%  F1={100*res['f1_5cls']:5.2f}%  "
                    f"10-Pair={100*res['pairwise_mean']:5.2f}%",
                    flush=True,
                )

            agg = {
                "mean_bacc_5cls": float(np.mean([v["bacc_5cls"] for v in per_subj.values()])),
                "std_bacc_5cls": float(np.std([v["bacc_5cls"] for v in per_subj.values()])),
                "mean_f1_5cls": float(np.mean([v["f1_5cls"] for v in per_subj.values()])),
                "mean_pairwise": float(np.mean([v["pairwise_mean"] for v in per_subj.values()])),
                "std_pairwise": float(np.std([v["pairwise_mean"] for v in per_subj.values()])),
                "per_subject": per_subj,
            }
            results["models"][mname][str(k_ch)] = agg
            print(
                f"  >>> MEAN [{mname:20s} | {k_ch:3d}ch] "
                f"5-cls={100*agg['mean_bacc_5cls']:5.2f}% +/- {100*agg['std_bacc_5cls']:4.2f}% | "
                f"10-Pair={100*agg['mean_pairwise']:5.2f}% +/- {100*agg['std_pairwise']:4.2f}% "
                f"(Lee et al. ref: 64.8% +/- 6.3%)",
                flush=True,
            )

        if peeg_model is not None:
            del peeg_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Finished {mname} in {time.time() - t0:.1f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved full results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()

"""PigMark's backward-compatible Braindecode PyTorch worker with optional BF16 & class weighting."""

import json
import math
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

BRAINDECODE_VERSION = "2.1.0"


class Epochs(Dataset):
    def __init__(self, path, indices, labels):
        self.path = path
        self.indices = indices
        self.labels = labels
        self.signals = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, offset):
        if self.signals is None:
            self.signals = np.load(self.path, mmap_mode="r", allow_pickle=False)
        index = self.indices[offset]
        window = torch.from_numpy(self.signals[index].copy())
        return window, self.labels[index], index


class Classifier(nn.Module):
    def __init__(self, encoder, dimension, n_classes, frozen):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(dimension, n_classes)
        self.frozen = frozen
        if frozen:
            self.encoder.requires_grad_(False)
            self.encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def forward(self, signal):
        return self.head(self.embed(signal))

    def embed(self, signal):
        patches = self.encoder(signal, return_features=True)["features"]
        return patches.mean(dim=(1, 2))


def checkpoint_state(path):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path, device="cpu")
    state = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model", "model_state_dict"):
        if key in state and isinstance(state[key], dict):
            return state[key]
    return state


def checkpoint_key(architecture, key):
    # DDP and backbone prefixes are used by some official releases.
    key = key.removeprefix("module.").removeprefix("backbone.")
    if architecture == "reve_base":
        return key.removeprefix("encoder.")
    if architecture == "csbrain":
        return (
            key.replace("encoder.layers.", "encoder.", 1)
            .replace(".linear1.", ".ff_block.0.")
            .replace(".linear2.", ".ff_block.3.")
            .replace("TemEmbedEEGLayer.", "temporal_embed.", 1)
            .replace("BrainEmbedEEGLayer.", "region_embed.", 1)
        )
    return key


def build_chs_info(metadata):
    names = metadata["channels"]
    xyz = metadata.get("channel_positions_xyz")
    chs_info = []
    for idx, name in enumerate(names):
        entry = {"ch_name": name}
        if xyz is not None and idx < len(xyz):
            pos = xyz[idx]
            entry["loc"] = [float(pos[0]) * 0.095, float(pos[1]) * 0.095, float(pos[2]) * 0.095] + [0.0] * 9
        chs_info.append(entry)
    return chs_info


def load_encoder(architecture, path, metadata):
    import braindecode
    from braindecode.models import CBraMod, CSBrain, REVE

    if braindecode.__version__ != BRAINDECODE_VERSION:
        raise RuntimeError(f"Expected Braindecode {BRAINDECODE_VERSION}, got {braindecode.__version__}")
    if metadata["sfreq"] != 200:
        raise ValueError("These three checkpoint adapters require a 200 Hz bundle")

    encoder_type, dimension = {
        "reve_base": (REVE, 512),
        "cbramod": (CBraMod, 200),
        "csbrain": (CSBrain, 200),
    }[architecture]
    encoder = encoder_type(
        n_outputs=None,
        n_times=metadata["n_times"],
        n_chans=len(metadata["channels"]),
        chs_info=build_chs_info(metadata),
        sfreq=metadata["sfreq"],
        on_non_divisible="pad",
    )

    # Reconstruction and task heads are unused; the common downstream head is new.
    if hasattr(encoder, "proj_out"):
        encoder.proj_out = nn.Identity()
    expected = encoder.state_dict()
    parameters = set(dict(encoder.named_parameters()))
    loaded = {}
    for original, tensor in checkpoint_state(path).items():
        key = checkpoint_key(architecture, original)
        # Geometry buffers come from the downstream bundle, never the checkpoint.
        if key not in parameters:
            continue
        if key in loaded:
            raise ValueError(f"Checkpoint contains conflicting keys for {key}")
        if not isinstance(tensor, torch.Tensor) or tensor.shape != expected[key].shape:
            raise ValueError(f"Checkpoint shape mismatch for {key}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite weights in {key}")
        loaded[key] = tensor
    missing = parameters - loaded.keys()
    if not loaded or missing:
        raise ValueError(
            f"Checkpoint loaded {len(loaded)} tensors and lacks {len(missing)} encoder tensors: "
            f"{', '.join(sorted(missing)[:8])}"
        )
    expected.update(loaded)
    encoder.load_state_dict(expected, strict=True)
    return encoder, dimension, len(loaded)


def batch_loader(path, rows, labels, args, cuda, seed, train=False):
    generator = torch.Generator()
    generator.manual_seed(seed)
    workers = args["loader_workers"]
    return DataLoader(
        Epochs(path, rows, labels),
        batch_size=args["batch_size"],
        shuffle=train,
        generator=generator,
        num_workers=workers,
        pin_memory=cuda,
        drop_last=False,
        persistent_workers=workers > 0 and train,
    )


def embedding_loader(model, loader, args, device, seed, use_bf16=False, train=False):
    """Reuse frozen embeddings across epochs within this trial."""
    model.eval()
    batches = []
    labels = []
    ids = []
    amp_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16 and device.type == "cuda"
        else torch.no_grad()
    )
    with torch.no_grad(), amp_ctx:
        for signals, target, indices in loader:
            embedding = model.embed(signals.to(device, non_blocking=True)).float()
            batches.append(embedding.cpu())
            labels.append(target)
            ids.append(indices)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(torch.cat(batches), torch.cat(labels), torch.cat(ids)),
        batch_size=args["batch_size"],
        shuffle=train,
        generator=generator,
        pin_memory=device.type == "cuda",
    )


@torch.inference_mode()
def predict(model, loader, device, use_bf16=False):
    model.eval()
    predictions = []
    probs_all = []
    actual = []
    for signals, labels, indices in loader:
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16 and device.type == "cuda",
        ):
            outputs = model(signals.to(device, non_blocking=True)).float()
        if not torch.isfinite(outputs).all():
            raise ValueError("Nonfinite evaluation logits")
        probs = torch.softmax(outputs, dim=1).cpu().tolist()
        preds = outputs.argmax(dim=1).cpu().tolist()
        predictions.extend(zip(indices.tolist(), preds, strict=True))
        probs_all.extend(probs)
        actual.extend(labels.tolist())
    return predictions, probs_all, actual


def balanced_accuracy(predictions, actual, classes):
    hits = [0] * classes
    counts = [0] * classes
    for (_, prediction), label in zip(predictions, actual, strict=True):
        hits[label] += int(prediction == label)
        counts[label] += 1
    return sum(hit / count for hit, count in zip(hits, counts, strict=True)) / classes


def compute_class_weights(train_indices, labels, n_classes, device):
    counts = [0] * n_classes
    for idx in train_indices:
        counts[labels[idx]] += 1
    total = len(train_indices)
    weights = [total / (n_classes * max(c, 1)) for c in counts]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def main(request_path, result_path):
    request = json.loads(request_path.read_text())
    if request["schema"] != 1:
        raise ValueError("Unsupported worker request schema")
    trial = request["trial"]
    spec = trial["spec"]
    partition = request["partition"]
    args = spec["training"]
    seed = spec["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    device = torch.device(request["device"])
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.backends.cudnn.benchmark = False

    precision = args.get("precision") or "fp32"
    use_bf16 = precision == "bf16" and cuda
    if use_bf16:
        torch.set_float32_matmul_precision("high")

    bundle = Path(request["dataset"]["bundle"])
    metadata = json.loads((bundle / "dataset.json").read_text())
    labels = [row["label"] for row in metadata["samples"]]
    classes = len(metadata["classes"])
    path = bundle / "signals.npy"
    signals = np.load(path, mmap_mode="r", allow_pickle=False)
    expected_shape = (len(labels), len(metadata["channels"]), metadata["n_times"])
    if signals.shape != expected_shape or signals.dtype != np.dtype("<f4") or not signals.flags.c_contiguous:
        raise ValueError(f"Expected C-order float32 signals with shape {expected_shape}")
    del signals

    architecture = spec["backend"]["architecture"]
    encoder, dimension, loaded = load_encoder(architecture, Path(spec["checkpoint"]["path"]), metadata)
    print(f"Verified {loaded} encoder tensors for {architecture} (precision={precision})", flush=True)
    frozen = spec["adaptation"] in ("frozen_backbone", "frozen_linear")
    model = Classifier(encoder, dimension, classes, frozen).to(device)
    selected = model.head if frozen else model
    optimizer = torch.optim.AdamW(
        (p for p in selected.parameters() if p.requires_grad),
        lr=args["learning_rate"],
        weight_decay=args["weight_decay"],
    )
    weight_tensor = (
        compute_class_weights(partition["train"], labels, classes, device)
        if args.get("class_weighting") == "balanced"
        else None
    )
    loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)
    training = batch_loader(path, partition["train"], labels, args, cuda, seed, train=not frozen)
    validation = batch_loader(path, partition["validation"], labels, args, cuda, seed)
    if frozen:
        training = embedding_loader(model, training, args, device, seed, use_bf16=use_bf16, train=True)
        validation = embedding_loader(model, validation, args, device, seed, use_bf16=use_bf16)
    best_epoch = 0
    best_score = -math.inf
    best_state = None

    for epoch in range(1, args["epochs"] + 1):
        selected.train()
        running_loss = torch.zeros((), device=device, dtype=torch.float64)
        for signal, label, _ in training:
            signal = signal.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16 and not frozen,
            ):
                loss = loss_fn(selected(signal), label)
            loss.backward()
            optimizer.step()
            running_loss += loss.detach() * len(label)
        total_loss = running_loss.item()
        if not math.isfinite(total_loss):
            raise ValueError("Nonfinite training loss")
        predictions, _, actual = predict(selected, validation, device, use_bf16=use_bf16 and not frozen)
        score = balanced_accuracy(predictions, actual, classes)
        print(f"epoch={epoch} loss={total_loss / len(training.dataset):.6f} val_balanced_accuracy={score:.6f}")
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {name: value.detach().to("cpu", copy=True) for name, value in selected.state_dict().items()}
        if args["patience"] and epoch - best_epoch >= args["patience"]:
            break

    selected.load_state_dict(best_state)
    test = batch_loader(path, partition["test"], labels, args, cuda, seed)
    predictions, probs_all, _ = predict(model, test, device, use_bf16=use_bf16)
    result_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "trial_id": trial["id"],
                "predictions": [
                    {"index": index, "class": prediction, "probs": probs}
                    for (index, prediction), probs in zip(predictions, probs_all, strict=True)
                ],
                "metadata": {
                    "best_epoch": best_epoch,
                    "selection_metric": "balanced_accuracy",
                    "validation_balanced_accuracy": best_score,
                    "loaded_encoder_tensors": loaded,
                    "precision": precision,
                    "class_weighting": args.get("class_weighting") or "none",
                    "torch": torch.__version__,
                    "braindecode": BRAINDECODE_VERSION,
                    "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(device) if cuda else None,
                },
            },
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main(*(Path(value) for value in sys.argv[1:]))

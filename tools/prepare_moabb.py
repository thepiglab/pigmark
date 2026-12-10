"""Export popular MOABB tasks as Pigmark dataset bundles."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def dataset_recipe(name):
    from moabb.datasets import BNCI2014_001, BNCI2014_004, BNCI2014_009, PhysionetMI
    from moabb.paradigms import MotorImagery, P300

    if name == "p300":
        return BNCI2014_009(), P300(fmin=1, fmax=24, resample=200), ["NonTarget", "Target"], (1, 24)
    if name == "bcic-2a":
        dataset = BNCI2014_001()
        classes = ["left_hand", "right_hand", "feet", "tongue"]
    elif name == "bcic-2b":
        dataset = BNCI2014_004()
        classes = ["left_hand", "right_hand"]
    else:
        # MOABB documents duplicate annotations on subject 88.
        dataset = PhysionetMI(imagined=True, executed=False)
        dataset.subject_list = [subject for subject in dataset.subject_list if subject != 88]
        classes = ["left_hand", "right_hand"]
    paradigm = MotorImagery(n_classes=len(classes), events=classes, fmin=1, fmax=40, resample=200)
    return dataset, paradigm, classes, (1, 40)


def normalize(signals):
    # MNE supplies volts. Compute per-epoch/channel statistics over time.
    mean = signals.mean(axis=-1, keepdims=True)
    sigma = signals.std(axis=-1, keepdims=True)
    epoch = (signals - mean) / np.maximum(sigma, 1e-8)
    if not np.isfinite(epoch).all():
        raise ValueError("Nonfinite epoch in data")
    return np.ascontiguousarray(epoch, dtype="<f4")


def export(args):
    # Keep MOABB and MNE caches under the explicitly selected data root.
    args.source_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MNE_DATA"] = str(args.source_cache.resolve())
    os.environ["MNE_DONTWRITE_HOME"] = "true"
    import mne
    import moabb

    dataset, paradigm, classes, passband = dataset_recipe(args.benchmark)
    requested = args.subjects or list(dataset.subject_list)
    if len(set(requested)) != len(requested) or not set(requested) <= set(dataset.subject_list):
        raise ValueError("Subjects must be unique and in the selected dataset")
    output = args.output.absolute()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    labels = {name: i for i, name in enumerate(classes)}
    samples = []
    channels = None
    n_times = None
    bounds = None

    with TemporaryDirectory(prefix=".pigmark-prep-", dir=output.parent) as tmp:
        stage = Path(tmp)
        bundle = stage / "bundle"
        bundle.mkdir()
        shards = []
        for subject in sorted(requested):
            epochs, y, rows = paradigm.get_data(dataset, [subject], return_epochs=True)
            signals = normalize(epochs.get_data())
            names = list(epochs.ch_names)
            if not len(signals) or len(signals) != len(rows) or len(rows) != len(y):
                raise ValueError(f"Inconsistent or empty epochs for subject {subject}")
            subject_times = signals.shape[2]
            if channels is None:
                channels, n_times = names, subject_times
                bounds = [float(epochs.times[0]), float(epochs.times[-1])]
            if (names != channels or subject_times != n_times
                    or epochs.info["sfreq"] != 200 or not np.allclose(bounds, [epochs.times[0], epochs.times[-1]])):
                raise ValueError(f"Channel or sampling geometry changed for subject {subject}")

            counts = Counter()
            for row, label in zip(rows.itertuples(index=False), y, strict=True):
                key = (str(row.subject), str(row.session), str(row.run))
                if key[0] != str(subject):
                    raise ValueError(f"Unexpected subject in {key}")
                ordinal = counts[key]
                counts[key] += 1
                samples.append({
                    "id": json.dumps((*key, ordinal), separators=(",", ":")),
                    "subject": key[0], "session": key[1], "run": key[2], "label": labels[label],
                })
            shard = stage / f"{subject}.npy"
            np.save(shard, signals, allow_pickle=False)
            shards.append(shard)
            print(f"{args.benchmark}: extracted {len(signals)} epochs for subject {subject}", flush=True)

        combined = np.lib.format.open_memmap(
            bundle / "signals.npy", mode="w+", dtype="<f4", shape=(len(samples), len(channels), n_times)
        )
        offset = 0
        for shard in shards:
            signals = np.load(shard, mmap_mode="r", allow_pickle=False)
            combined[offset : offset + len(signals)] = signals
            offset += len(signals)
        combined.flush()
        del combined
        (bundle / "dataset.json").write_text(json.dumps({
            "schema": 1,
            "dataset": dataset.code,
            "task": "p300_target_detection" if args.benchmark == "p300" else "motor_imagery",
            "version": f"pigmark-moabb-v1/moabb-{moabb.__version__}/mne-{mne.__version__}",
            "sfreq": 200,
            "channels": channels,
            "n_times": n_times,
            "classes": classes,
            "samples": samples,
            "preprocessing": {
                "subjects": sorted(requested),
                "bandpass_hz": passband,
                "epoch_relative_seconds": bounds,
                "dataset_interval_seconds": dataset.interval,
                "normalization": "per-channel, per-epoch z-score; 1e-8 V standard deviation floor",
            },
        }, indent=2, allow_nan=False) + "\n")
        bundle.rename(output)
    print(f"Prepared {len(samples)} epochs in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["bcic-2a", "bcic-2b", "physionet-mi", "p300"])
    parser.add_argument("--source-cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--subjects", nargs="+", type=int, help="Optional subject IDs for a small pilot.")
    export(parser.parse_args())

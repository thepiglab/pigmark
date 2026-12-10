# Pigmark

Pigmark runs EEG foundation model comparisons on subject-held-out data. Rust plans trials, assigns subjects to folds, verifies prediction coverage, computes scores, and generates Slurm job arrays. The bundled PyTorch worker owns training and checkpoint selection and uses Braindecode 2.1.0 for the REVE-base, CBraMod, and CSBrain encoder implementations. MOABB handles raw dataset access and epoch extraction. Pigmark has no runtime dependency on EEG-Arena or EEG-FM-Bench.

## Set up a pilot

Build with Rust 1.89 or newer. Create a Python environment on the cluster, install a PyTorch build for its CUDA drivers, and install the worker and data packages.

```sh
cargo build --release --locked
python -m pip install -r requirements-worker.txt -r requirements-data.txt
```

Place the pretrained files under `weights/` for the example configs.

| Model | File under `weights/` | Source |
| --- | --- | --- |
| REVE-base | `reve-base.safetensors` | Download [model.safetensors](https://huggingface.co/brain-bzh/reve-base/blob/main/model.safetensors) |
| CBraMod | `cbramod.bin` | Download [pytorch_model.bin](https://huggingface.co/braindecode/cbramod-pretrained/blob/main/pytorch_model.bin) |
| CSBrain | `CSBrain.pth` | Use the pretrained file in the [official weights folder](https://drive.google.com/drive/folders/1je-1TtdHv6klcd-kTlPNkiA1wLrxybva) |

The worker requires every parameter in the downstream encoder to load with a matching shape. It uses PyTorch's weights-only loader for PyTorch files. An incompatible or missing checkpoint fails the trial.

Prepare a BCIC IV 2a bundle. `--subjects` is useful for checking the pipeline on three subjects. Omit it for a benchmark campaign.

```sh
python tools/prepare_moabb.py bcic-2a --source-cache data/source --output data/bcic-2a-pilot --subjects 1 2 3
target/release/pigmark plan --config examples/pilot.json --output runs/pilot
target/release/pigmark run --plan runs/pilot --index 0 --device cuda
target/release/pigmark report --plan runs/pilot > runs/pilot/scores.csv
```

The pilot has three zero-based indices, one per model. Omit `--index` to run all three serially. Use `--device cpu` for a smoke test. Set `python` in the config to the cluster environment's absolute Python path if the batch job will have a different `PATH`. Example paths are relative to the config file. Plans are written to new directories and keep resolved paths, so create Slurm plans using storage visible at the same paths from every compute node.

## Run a cluster campaign

[examples/popular.json](examples/popular.json) covers BCIC IV 2a four-class imagery, BCIC IV 2b left/right imagery, PhysioNet EEG Motor Movement/Imagery left/right imagery, and BNCI 2014-009 P300 target detection. Prepare each bundle once on CPU nodes. For a full campaign, the BCIC IV 2a path should point to a bundle prepared with all subjects.

```sh
python tools/prepare_moabb.py bcic-2b --source-cache data/source --output data/bcic-2b
python tools/prepare_moabb.py bcic-2a --source-cache data/source --output data/bcic-2a
python tools/prepare_moabb.py physionet-mi --source-cache data/source --output data/physionet-mi
python tools/prepare_moabb.py p300 --source-cache data/source --output data/p300

target/release/pigmark plan --config examples/popular.json --output runs/campaign
target/release/pigmark slurm-script --plan runs/campaign --concurrency 17 --cpus 8 --memory-gib 32 --time 04:00:00 > runs/campaign/array.sbatch
sbatch runs/campaign/array.sbatch
```

The generated script requests one GPU per trial and inherits Slurm's GPU visibility. Supply any site-specific partition or account with `sbatch`. Start with a small concurrency and increase it as storage throughput allows. You can rerun the same array after failures. Completed trials are skipped, failed or interrupted trials get a new attempt, and each attempt has its own request, log, and predictions. The shared run filesystem should support cross-node file locking and atomic file publication.

```sh
target/release/pigmark report --plan runs/campaign --strict > runs/campaign/scores.csv
```

The report records one row per planned trial, including status, fold, seed, overlap annotation, and metrics for completed trials. `--strict` exits nonzero if any trials are incomplete. Run artifacts live under `runs/<trial-id>/` within the plan. An attempt with no terminal result may be active or interrupted. Slurm tracks actual job state.

## Evaluation protocol

- The importer writes float32 signals at 200 Hz with recorded filter and epoch settings. It standardizes each epoch and channel over time and keeps subject, session, run, and epoch IDs. Workers memory-map the same immutable signal file.
- Pigmark assigns whole subjects to seeded folds. The chosen fold is test, the next fold is validation, and the rest are training. It rejects folds missing a class in any partition. Model-training seeds vary independently of partition assignment. Each model in a comparison receives the same rows.
- All three models use the same mean-pooled linear classification head. Frozen-backbone trials extract train and validation embeddings once per trial. Full fine-tuning updates the encoder and head. Both select the best epoch by validation balanced accuracy and evaluate the restored checkpoint on test once. Rust computes accuracy, balanced accuracy, macro F1, and Cohen's kappa from exactly one prediction per planned test row.
- The config can record `known`, `none_known`, or `unknown` pretraining overlap by model and benchmark. The CSV keeps that annotation with each result. Use a common set of eligible tasks and folds when aggregating. This is Pigmark's protocol, so published scores from other suites are context for matched reruns.
- The plan records hashes of the input metadata, signals, checkpoints, and exact row partitions. At run time the built-in path checks the checkpoint hash and the data manifest hash, and checks the large signal file's size and modification time to avoid rereading it for every trial. Treat bundles as immutable. Replan if preprocessing or weights change. The worker also records the PyTorch, CUDA, and Braindecode versions used.

## Bring your own model or data

To run your model, add a model entry with a command backend. Pass absolute paths for worker arguments that reference files because the worker starts in its attempt directory.

```json
{
  "id": "my-model",
  "backend": {
    "kind": "command",
    "argv": ["/shared/env/bin/python", "/shared/project/eval_worker.py"],
    "revision": "model-eval-v1"
  },
  "checkpoint": "/shared/weights/my-model.safetensors"
}
```

Pigmark appends two arguments, the request JSON path and prediction JSON path. The request contains `trial.spec`, `device`, `dataset.bundle`, and `partition` with zero-based `train`, `validation`, and `test` row arrays. The worker should honor the adaptation and training settings and use only validation for model selection. Write one prediction per test row in the prediction JSON. Any training metrics or environment information can go in `metadata`.

```json
{
  "schema": 1,
  "trial_id": "<request.trial.id>",
  "predictions": [{"index": 42, "class": 1}],
  "metadata": {"best_epoch": 3}
}
```

For another dataset, provide a bundle with a C-order little-endian float32 `signals.npy` of shape `[epochs, channels, time]` and a `dataset.json` file. The JSON contains `schema` (1), `dataset`, `task`, `version`, `sfreq`, `channels`, `n_times`, `classes`, and one ordered `samples` entry per signal row. Each sample gives `id`, `subject`, `session`, `run`, and zero-based integer `label`. The built-in checkpoints expect 200 Hz signals and electrode names recognized by their encoder.

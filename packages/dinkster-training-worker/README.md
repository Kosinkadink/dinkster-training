# dinkster-training-worker

This package executes Dinkster training nodes in a dedicated isolated process.
It retains the durable session handle, claim/fence/commit ledger, recovery
checkpoints, cancellation pauses, replay, and completion behavior.

This development worker is separate from [Dinkster's released inference
stack](https://github.com/Kosinkadink/Dinkster). After the [workspace setup](../../README.md#install-and-run-the-cpu-example)
with Git, uv and Python 3.12+, run this from the repository root:

```sh
uv run --locked --all-packages --all-extras pytest -q tests/test_training_worker.py::test_killed_worker_restarts_from_recovery_checkpoint
```

The test uses the fake backend and a temporary journal. It should recover
without a GPU or checkpoint file.

## Configure the worker process

Required environment variables:

- `DINKSTER_TRAINING_JOURNAL`: training SQLite journal path.
- `DINKSTER_TRAINING_BACKEND`: `fake` or `sd15-lora`.
- `DINKSTER_TRAINING_CHECKPOINT_ROOT`: checkpoint root for `sd15-lora`.

The SD1.5 backend also accepts:

- `DINKSTER_TRAINING_DEVICE`: governed process device, default `cuda:0`.
- `DINKSTER_TRAINING_RAM_BYTES`: model-operation RAM reservation, default 8 GiB.
- `DINKSTER_TRAINING_VRAM_BYTES`: CUDA reservation, default 8 GiB.

The `sd15-lora` extra brings in the [Torch backend](../dinkster-training-torch/README.md).
The workspace setup includes it. Selecting `fake` does not import torch.

Model residency exists only during a reserved create or advance invocation.
The worker unloads `dinkster_inference` models before releasing that invocation's
reservation; it never reuses an inference worker or retains an unaccounted hot
model between calls.

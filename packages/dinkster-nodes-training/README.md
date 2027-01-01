# Dinkster training nodes

These graph nodes pass a session handle between steps. The [worker](../dinkster-training-worker/README.md)
owns the training state, so a loop can advance a session without passing model
weights through the graph. Creating a session, running a dry run, advancing,
completing and exporting all require a bound training service.

This is a development pack, separate from the default
[Dinkster installation](https://github.com/Kosinkadink/Dinkster). Follow the
[workspace setup](../../README.md#install-and-run-the-cpu-example) with Git,
uv and Python 3.12+. From the repository root, check that the training packs
compose with the engine without loading a checkpoint:

```sh
uv run --locked --all-packages --all-extras pytest -q tests/test_training_worker.py::test_training_packs_compose_beside_foundation
```

The test should pass. See [the worker tests](../../tests/test_training_worker.py)
for examples of committing loop steps and recovering a stopped worker.

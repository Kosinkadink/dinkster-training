# Dinkster training nodes

These graph nodes pass a session handle between steps. The [worker](../dinkster-training-worker/README.md)
owns the training state, so a loop can advance a session without passing model
weights through the graph. Creating a session, running a dry run, advancing,
completing and exporting all require a bound training service.

This is a development pack, separate from the default
[Dinkster installation](https://github.com/Kosinkadink/Dinkster). Follow the
[CUDA workspace setup](../../README.md#train-an-sd15-lora-on-cuda) to train
one step, then use the [SD1.5 configuration](../dinkster-training-torch/README.md#configuration)
for the node inputs. See [the worker tests](../../tests/test_training_worker.py)
for examples of committing loop steps and recovering a stopped worker.

# TorchKit

A minimal collection of reusable utilities for PyTorch development, tailored to my needs and based on selected core implementations from [D2L](https://github.com/smolix/d2l-neu).

## Public API

- `torchkit` provides training abstractions (`Module`, `Classifier`, `Trainer`,
  `DataModule`, `ProgressBoard`) and core utilities for data, devices,
  benchmarking, and checkpoints.
- `torchkit.functional` provides stateless PyTorch tensor operations.
- `torchkit.plotting` provides plotting and image display utilities using
  optional dependencies.

Future reusable neural network layers, such as attention, belong in
`torchkit.nn`. These layers will inherit from PyTorch's `torch.nn.Module`.
TorchKit's training-oriented `Module` and `Classifier` remain in the root
namespace.

```python
import torchkit as tk

trainer = tk.Trainer(max_epochs=5)
mask = tk.functional.causal_mask(4)
tk.plotting.plot([1, 2, 3], [3, 2, 1])
```

## Follow training live

Training runs headlessly by default. The Trainer records metrics in
`trainer.history` and curves in its ProgressBoard without importing plotting
dependencies.

Install the plotting extra to display figures in a notebook and opt in before
training:

```python
trainer.board.display = True
trainer.fit(model, data)
```

The ProgressBoard displays an SVG figure and updates it after each epoch.
When `D2L_NB_CAPTURE=1` is set for the D2L notebook build, the board publishes
only the final figure. For standalone plots, use `tk.plotting.plot` with
your data and optional Matplotlib axes. To use pyplot directly, import it
with `from matplotlib import pyplot as plt`.

## Install from another project

Use Python 3.13 or later in the project that will import TorchKit. Once an
installable TorchKit revision is available on GitHub, add this line to that
project's `requirements.txt`, replacing `FULL_COMMIT_SHA` with its commit SHA.

```text
torchkit @ git+https://github.com/nguyenhothanhtam0709/torchkit.git@FULL_COMMIT_SHA
```

To opt into plotting and notebook display, use the extra in the Git
requirement:

```text
torchkit[plotting] @ git+https://github.com/nguyenhothanhtam0709/torchkit.git@FULL_COMMIT_SHA
```

The extra installs Matplotlib, IPython, and Matplotlib Inline. Base
installation supports training without these dependencies. Version constraints
in `pyproject.toml` are lower bounds, and `uv.lock` records the development
environment.

Install the dependencies and verify the import from the consuming project's
environment.

```sh
python -m pip install -r requirements.txt
python -c 'import torchkit as tk'
```

For local development from a TorchKit checkout, install it in editable mode.

```sh
python -m pip install -e /path/to/torchkit
# With optional plotting support:
python -m pip install -e '/path/to/torchkit[plotting]'
```

For development with uv, run `uv sync --extra plotting` followed by
`uv run --extra plotting pytest` for the full test suite. Use
`uv sync` and `uv run pytest` to run with base dependencies.
Tests are grouped by source module under `tests/core/`, `tests/functional/`,
and `tests/plotting/`. Plotting tests are skipped when the extra is absent.
Add `tests/nn/` when introducing neural network layers.

## Inspect a model

Call `model.summary()` to print the layers and parameter counts of any TorchKit
`Module`. To include output shapes, pass a sample input or its shape, including
the batch dimension. For a model on one device, the summary uses that device
for the sample input. For a model on multiple devices, pass sample tensors
on the devices expected by the model.

```python
model.summary()
model.summary(sample_input)
model.summary(input_size=(batch_size, 1, 28, 28))
```

Use `model.summary(input_size=X_shape)` in place of `classifier.layer_summary(X_shape)`.
For lazy layers, run a forward pass or call `model.apply_init((sample_input,))`
before requesting output shapes.

## Train on CPU, Apple MPS, or CUDA

Use `tk.num_gpus()` to count devices on the available backend. It prefers
CUDA over Apple MPS and returns zero when neither is available.

Use `tk.Trainer(max_epochs=5)` with a CPU model and CPU batches. By default,
`num_gpus=0` and the Trainer leaves the model and batches on their devices.

With `num_gpus=1` or higher, the Trainer moves the model and batches to
`cuda:0` when CUDA is available, or to `mps` when only Apple MPS is available.
On CUDA, it enables cuDNN benchmarking unless PyTorch deterministic algorithms
or cuDNN's deterministic mode is enabled. If neither CUDA nor MPS is
available, the Trainer leaves the model and batches on their devices.

If the DataModule has only a training loader, use
`trainer.evaluate(model, data, train=True)` to evaluate it. The default call
expects a validation loader. With gradient clipping enabled, every parameter
with `requires_grad=True` must receive a gradient on each training step.
A missing gradient raises `TypeError`.

When `Module.configure_optimizers()` returns an optimizer and a learning-rate
scheduler, the Trainer calls `scheduler.step()` immediately after
`optimizer.step()` on each training minibatch. Configure the schedule's step
intervals in minibatches.

## Load batches from arrays

Pass features and targets to `tk.ArrayData`. Both loaders use the supplied
arrays. The train loader shuffles and the validation loader keeps the original
order. Define a `DataModule` with separate loaders for held-out validation.

```python
data = tk.ArrayData(X, y, batch_size=32)
train_loader = data.train_dataloader()
```

## Benchmark a PyTorch operation

Put the workload on CPU, CUDA, or MPS and pass its devices to `tk.Benchmark`.
The class runs `warmup` calls, then times `repeats` calls. It waits for GPU
work before and after timing. `result.time` reports average seconds per
call, and printing the result shows milliseconds per call.

```python
x = torch.randn(1024, 1024, device="mps")
result = tk.Benchmark(lambda: x @ x, devices=[x.device])
print(result)
```

## Save and restore a checkpoint

After training, pass a string path, the model, the optimizer, and the step
to `tk.save_checkpoint`. Pass the model and optionally the optimizer to
`tk.load_checkpoint`. Read the saved step from the returned dictionary.

```python
tk.save_checkpoint("training.pt", model, optimizer, step)
checkpoint = tk.load_checkpoint("training.pt", model, optimizer)
step = checkpoint["step"]
```

The helpers save and restore PyTorch's CPU RNG state. They also save CUDA and
Apple MPS RNG states when the corresponding backends are available, and restore
saved states for any available backends. Loading an older checkpoint without an
MPS RNG state leaves the current MPS random stream unchanged.
To save and restore a separate `torch.Generator` state, pass `rng=generator` to
both helpers. Loading with `rng` raises `KeyError` if the checkpoint was saved
without `rng`. By that point the helper has already loaded the model state and
the optimizer state if an optimizer was supplied.

`tk.load_checkpoint` uses the devices recorded in the checkpoint. To load a
checkpoint onto a different device, call
`torch.load(path, map_location="cpu", weights_only=True)` directly. Apply the
saved model and optimizer states to a model and optimizer already initialized
on the destination device, and restore any RNG state you need from the
returned dictionary.

If you pass a dataclass as `cfg`, use values supported by PyTorch's
`weights_only=True` loader. For example, store a filesystem path as a string.
A `pathlib.Path` can be saved but raises `UnpicklingError` when loaded with
PyTorch's default allowlist.

## Acknowledgements

TorchKit extracts selected PyTorch utilities from [Dive into Deep Learning -
Quarto rebuild](https://github.com/smolix/d2l-neu), at revision
[`33a4ee1cf0441e10e7750ffbfda07981943ba5e0`](https://github.com/smolix/d2l-neu/blob/33a4ee1cf0441e10e7750ffbfda07981943ba5e0/d2l/torch.py).
Additional utilities are adapted from revision
[`64265ece85966d3ace14b889cbb42cc9c0ab0cca`](https://github.com/smolix/d2l-neu/blob/64265ece85966d3ace14b889cbb42cc9c0ab0cca/d2l/torch.py).
The extracted code is covered by the upstream [MIT-0 sample-code license](LICENSE),
which includes the upstream copyright notices.

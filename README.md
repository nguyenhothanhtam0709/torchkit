# TorchKit

A minimal collection of reusable utilities for PyTorch development, tailored to my needs and based on selected core implementations from [D2L](https://github.com/smolix/d2l-neu).

## Follow training live

In a notebook, the Trainer's ProgressBoard displays an SVG figure and updates it
after each epoch. For headless runs, set `trainer.board.display = False` before
calling `trainer.fit(model, data)`. The Trainer still records metrics in
`trainer.history`.

When `D2L_NB_CAPTURE=1` is set for the D2L notebook build, the board publishes
only the final figure. For standalone plots, use `tk.plot` with your data and
optional Matplotlib axes, or use `tk.plt` to access Matplotlib's pyplot directly.

## Install from another project

Use Python 3.13 or later in the project that will import TorchKit. Once an
installable TorchKit revision is available on GitHub, add this line to that
project's `requirements.txt`, replacing `FULL_COMMIT_SHA` with its commit SHA.

```text
torchkit @ git+https://github.com/nguyenhothanhtam0709/torchkit.git@FULL_COMMIT_SHA
```

Install the dependencies and verify the import from the consuming project's
environment.

```sh
python -m pip install -r requirements.txt
python -c 'import torchkit as tk'
```

For local development from a TorchKit checkout, install it in editable mode.

```sh
python -m pip install -e /path/to/torchkit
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

The helpers save and restore PyTorch's CPU RNG state. When CUDA is available,
they save its RNG states and restore any CUDA RNG states in the checkpoint.
To save and restore a separate
`torch.Generator` state, pass `rng=generator` to both helpers. MPS RNG
capture and device remapping are caller responsibilities.

## Acknowledgements

TorchKit extracts selected PyTorch utilities from [Dive into Deep Learning -
Quarto rebuild](https://github.com/smolix/d2l-neu), at revision
[`33a4ee1cf0441e10e7750ffbfda07981943ba5e0`](https://github.com/smolix/d2l-neu/blob/33a4ee1cf0441e10e7750ffbfda07981943ba5e0/d2l/torch.py).
The extracted code is covered by the upstream [MIT-0 sample-code license](LICENSE),
which includes the upstream copyright notices.

# TorchKit

A minimal collection of reusable utilities for PyTorch development, tailored to my needs and based on selected core implementations from [D2L](https://github.com/smolix/d2l-neu).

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

## Acknowledgements

TorchKit extracts selected PyTorch utilities from [Dive into Deep Learning -
Quarto rebuild](https://github.com/smolix/d2l-neu), at revision
[`33a4ee1cf0441e10e7750ffbfda07981943ba5e0`](https://github.com/smolix/d2l-neu/blob/33a4ee1cf0441e10e7750ffbfda07981943ba5e0/d2l/torch.py).
The extracted code is covered by the upstream [MIT-0 sample-code license](LICENSE),
which includes the upstream copyright notices.

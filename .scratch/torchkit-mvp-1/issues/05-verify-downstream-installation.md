# 05: Verify installation in a downstream project

**What to build:** A developer can install the TorchKit wheel in a clean environment and has instructions for consuming TorchKit from another project such as `learn-ml`.

**Blocked by:** 04

**Status:** ready-for-agent

- [ ] Build the wheel with uv and install it with its declared dependencies in a clean Python 3.12 environment outside the source checkout.
- [ ] The wheel exposes `HyperParameters`, `Module`, `DataModule`, `Trainer`, and `ProgressBoard` from `torchkit`.
- [ ] Document installation from a pinned Git revision or available release tag and from an editable local checkout.

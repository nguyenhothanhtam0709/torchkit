# 04: Save and restore a training checkpoint

Type: implementation
Blocked by: 01

Status: ready-for-agent

A developer can save model and optimizer state after a CPU training run and restore that state through the upstream checkpoint API.

- [ ] `save_checkpoint` and `load_checkpoint` are available from the installed `torchkit` package.
- [ ] A CPU round-trip through the public helpers restores trained model weights, optimizer state, and RNG state, and returns the saved step.
- [ ] The checkpoint functions match the pinned D2L source verbatim. Document the CPU RNG state, optional CUDA and caller-supplied generator state, and the upstream limits on automatic MPS RNG capture and device remapping.

[MVP 1 spec](../spec.md)

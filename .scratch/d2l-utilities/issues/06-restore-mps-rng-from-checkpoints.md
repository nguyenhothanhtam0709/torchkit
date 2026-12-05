# 06: Restore MPS RNG from a checkpoint

Type: implementation
Blocked by: None
Status: ready-for-agent

## What to build

Restore the next Apple MPS random draw along with saved model and optimizer state while keeping old checkpoints readable.

## Acceptance criteria

- [ ] Preserve the checkpoint helper signatures, existing keys, and returned dictionary. Save `mps_rng` when MPS is available and restore it only when MPS is available and the key exists, following the `cuda_rng` pattern.
- [ ] An MPS round-trip test checks model state, SGD momentum, saved step, and exact replay of the next MPS draw. Retain the existing CPU checkpoint test.
- [ ] An MPS test loads a checkpoint without `mps_rng`, verifies that the saved state is restored, and confirms that the MPS RNG state stays as it was before loading.
- [ ] The README describes the new MPS RNG behavior and retains the CPU deserialization workflow for cross-device loads.

[Parent spec](../spec.md)

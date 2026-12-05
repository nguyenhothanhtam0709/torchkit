# 06: Restore MPS RNG from a checkpoint

Type: implementation
Blocked by: None
Status: resolved

## What to build

Restore the next Apple MPS random draw along with saved model and optimizer state while keeping old checkpoints readable.

## Acceptance criteria

- [x] Preserve the checkpoint helper signatures, existing keys, and returned dictionary. Save `mps_rng` when MPS is available and restore it only when MPS is available and the key exists, following the `cuda_rng` pattern.
- [x] An MPS round-trip test checks model state, SGD momentum, saved step, and exact replay of the next MPS draw. Retain the existing CPU checkpoint test.
- [x] An MPS test loads a checkpoint without `mps_rng`, verifies that the saved state is restored, and confirms that the MPS RNG state stays as it was before loading.
- [x] The README describes the new MPS RNG behavior and retains the CPU deserialization workflow for cross-device loads.

## Answer

Commit `affbdd1` added optional MPS RNG state to checkpoint save and restore. Real MPS tests verify exact replay, SGD momentum, saved step, and legacy loading with the random state preserved. The README retains CPU deserialization for cross-device loads. The ticket worktree passed all 46 tests with Apple MPS available.

[Parent spec](../spec.md)

# 09: Document Trainer scheduler stepping per minibatch

Type: documentation
Blocked by: None
Status: resolved

## What to build

Help users configure learning-rate schedules with the update frequency that `Trainer` already uses.

## Acceptance criteria

- [x] The README explains that when a scheduler is configured, `Trainer` calls `scheduler.step()` after each minibatch's `optimizer.step()`.
- [x] The documentation matches the existing training loop.

## Answer

Commit `436d34f` documented that the Trainer steps the scheduler after each minibatch optimizer update and added the pinned D2L attribution. A public Trainer run verified optimizer and scheduler order across two epochs, including partial minibatches.

[Parent spec](../spec.md)

# 09: Document Trainer scheduler stepping per minibatch

Type: documentation
Blocked by: None
Status: ready-for-agent

## What to build

Help users configure learning-rate schedules with the update frequency that `Trainer` already uses.

## Acceptance criteria

- [ ] The README explains that when a scheduler is configured, `Trainer` calls `scheduler.step()` after each minibatch's `optimizer.step()`.
- [ ] The documentation matches the existing training loop.

[Parent spec](../spec.md)

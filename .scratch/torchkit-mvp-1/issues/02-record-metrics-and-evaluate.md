# 02: Record named metrics and evaluate a data split

**What to build:** A developer can report named metrics from a `Module`, read example-weighted epoch results, fit with training data alone, and evaluate either data split on demand.

**Blocked by:** 01

**Status:** ready-for-agent

- [ ] The `Trainer` accepts a scalar loss tensor or a dictionary of batch-mean metrics containing `loss` from either step.
- [ ] `trainer.history` records each reported metric for its split, weighted by example count across batches, including a short final batch.
- [ ] A fit with no validation loader records training history and completes successfully.
- [ ] The public `Trainer.evaluate` workflow reports metrics for the requested split. The behavior is verified through public Trainer methods and observable results.

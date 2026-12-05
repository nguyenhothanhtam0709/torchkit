# TorchKit

A minimal collection of reusable utilities for PyTorch development,
based on selected core implementations from [D2L](https://github.com/smolix/d2l-neu/tree/main/d2l).

## Principles

- Support PyTorch exclusively.
- Use dependency APIs directly at internal call sites, such as `torch.randn(...)`
  and `x.reshape(...)`. Do not re-export dependency APIs from TorchKit. Name
  the underlying library in each wrapper's docstring.
- Prefer simplicity over abstraction.
- Avoid overengineering and unnecessary dependencies.
- Keep implementations small, readable, and reusable.
- Preserve attribution for code adapted from D2L.
- Do not introduce support for other ML frameworks.

## Agent skills

### Issue tracker

For issues and specs stored as local Markdown under `.scratch/`, read `docs/agents/issue-tracker.md`.

### Triage labels

When triaging a ticket, read the default role mapping in `docs/agents/triage-labels.md`.

### Domain docs

Before exploring the codebase for an engineering skill, read the single-context layout in `docs/agents/domain.md`.

# Issue tracker

Issues and specs live in `.scratch/<feature-slug>/`. Store the spec in `spec.md` and each ticket in its own `issues/<NN>-<slug>.md` file, starting at `01`.

Record triage state in a `Status:` line near the top of the ticket using the values in `triage-labels.md`. Append discussion under `## Comments`.

When a skill asks you to publish, create the spec or ticket at its corresponding path. When it asks you to fetch a ticket, read the referenced file. Resolve a ticket number within its feature directory.

## Wayfinding

- Keep the map in `.scratch/<effort>/map.md` with Notes, Decisions-so-far, and Fog sections. Store child tickets in the effort's `issues/` directory.
- Record the ticket's kind in a `Type:` line and dependencies in a `Blocked by: NN, NN` line near the top. A ticket is unblocked when every listed blocker is resolved.
- Pick the first open, unblocked, unclaimed ticket by number. Set `Status: claimed` before starting.
- Add the answer under `## Answer`, set `Status: resolved`, and append a summary with a link to the ticket under Decisions-so-far in the map.

# ADR-0002: Topic: 3.10 tip degradation as the main project, 1.12 data quality on the side

- Status: Accepted
- Date: 2026-12-15
- Decision basis: user decision in session 2026-12-15 ("follow the idea of 3.10 plus 1.12")
- Supersedes / superseded by: none

## Context

62 challenges filed 2026-12-14; shortlist 1.12, 1.20, 1.23, 2.10, 3.1, 3.8, 3.10. The
[decision guide](../plans/2026-12-14-decision-guide-3-10-1-12.md) recommended option D: 3.10 main, 1.12 as a
by-product if real silicon data exist. The 1.12 SharePoint dataset needs a sign-in (2026-12-14).
New fact (user, 2026-12-15): the team already has its own Nanosurf AFM and STM data of silicon. The AFM data is
probably not atomic resolution (user's recollection, not checked). Not verified: file formats, count, scan parameters.

## Alternatives

Options A-E in the decision guide (3.10 only, 1.12 only, shared scan-health core, 3.10 + 1.12 side, plus Naio
agent loop). Other shortlisted challenges were not chosen.

## Decision and rationale

Option D. 3.10 has a scorer, unlimited labelled data and a simple baseline. Our own Nanosurf silicon data removes
the main 1.12 risk (no real data), so 1.12 is no longer conditional on the SharePoint access.

## Consequences and revisit conditions

- 1.12 asks for AFM silicon images: our AFM data is on target. STM data is optional, used only if it adds a
  clear demo (for example a known lattice as ground truth for "detail vs noise").
- Revisit if the guide's checkpoint 2 fails (median latency > 300 lines) or our silicon data turn out unusable.

## Sources

[Decision guide](../plans/2026-12-14-decision-guide-3-10-1-12.md),
[challenges](../sources/2026-12-14-hackathon-challenges.md), [Auburn emulator](../concepts/auburn-tip-emulator.md).

# Plan: project setup before the hackathon

- Status: Active
- Created: 2026-12-11
- Objective: both machines can work on one repo, one KB, one env before Mon 2026-12-14.
- Source: [brainstorming notes](../sources/2026-12-11-brainstorming.md), section "What we need now".

## Steps

| # | Item | Status | Evidence / note |
|---|---|---|---|
| 1 | Shared KB scaffold | Done | this folder, 2026-12-11 |
| 2 | Git repo with `origin`, first push | Done | 2026-12-11 |
| 3 | Research prior hackathons | Done | [summary](../sources/2026-12-11-research-prior-hackathons.md) |
| 4 | Explore Nanosurf Python packages | Done (web); hardware check open | [summary](../sources/2026-12-11-research-nanosurf-python.md) |
| 5 | AFM digital twin: build or reuse | Tested 2026-12-14; decision pending | [summary](../sources/2026-12-11-research-digital-twins.md): reuse DTMicroscope for AFM, no STM twin exists; [how-to](../concepts/digital-twins-2026.md) |
| 9 | (optional, only if hardware is used) On instrument PC: scripting option active? `nanosurf` 2.0.7 vs 1.14.1 with Naio? simulation mode scriptable? | Planned | needs Naio control software |
| 10 | Check what is allowed (own instrument, own project) | Deferred | user: decide when challenges are released 2026-12-14 |
| 6 | Shared conda env | Done on both PCs | `microhack`, Python 3.12.16, `environment.yml`; PC 2 created 2026-12-14 |
| 7 | Second machine onboarding | Done 2026-12-14 | PC 2: clone, `/kb-resume` gave the same next action, env created, `CLAUDE.local.md` written; imports, BLAS and matplotlib draw pass under `conda run`. Full check 2026-12-15: DTMicroscope server and tour, `dt_feedback`, Auburn emulator and tour all pass on PC 2 ([session](../sessions/2026-12-15-090230-pc2-full-check.md)) |

## Proposed workflow (proposal, not yet accepted)

- Sync: everything shared lives in the repo. `git pull` at session start,
  `/kb-checkpoint` then commit and push at session end. Project-level
  `.claude/` (skills, later `settings.json`, MCP config in `.mcp.json`) is
  committed, so both PCs get identical Claude setup without syncing `~/.claude`.
- Memory: the KB replaces per-machine Claude memory. Same Claude account on
  several machines does not share `~/.claude/projects/.../memory`.
- KB write conflicts: take turns on `current-task.md` and `log.md`; topic
  pages are per-topic files, so parallel work on different topics merges cleanly.
  Short-lived branches per person, merge to `main` often.
- Env: one `environment.yml` in the repo, each PC creates the env from it;
  heavy experiment output stays out of git.
- Second machine: `git clone`, create env from `environment.yml`, start Claude
  Code in the root, run `/kb-resume`.

## Acceptance criteria
Second machine clones, runs `/kb-resume`, and gets the same next action.

# Plans

Living plans for multi-step work. Statuses: Planned, Active, Blocked, Done, Superseded.

| Plan | Status | Next action / dependency |
|---|---|---|
| [Project setup](2026-12-11-project-setup.md) | Active | Both PCs verified (PC 2 full check 2026-12-15). Open: rows 5 (twin: build or reuse), 9 and 10 (hardware, what is allowed) |
| [Decision guide 3.10 + 1.12](2026-12-14-decision-guide-3-10-1-12.md) | Superseded | Topic decided ([ADR-0002](../decisions/0002-topic-3-10-main-1-12-side.md)); checkpoints replaced by the overview's targets |
| [Scan co-pilot overview](2026-12-15-scan-copilot-overview.md) | Active | Scope reference with amendments (ADR-0003); work follows the milestone plan |
| [Milestone plan](2026-12-15-milestone-plan.md) | Active | Milestone 0; start one orchestrating session per track |
| [Track A: tip and official scoring](track-a-tip.md) | Active | A2 detector through the harness (val 13 of 40 missed); next: graded information weight |
| [Track B: simulator, control, viewer, agent](track-b-sim-control.md) | Active | P0.1 shared interfaces in `copilot/` (simulator loop done) |
| [Track Q: quality score, 1.12](track-q-quality.md) | Active | Report card of the 40 real files done; next: night job's result, write-up text |
| [Night plan 2026-12-15](2026-12-15-night-plan.md) | Completed | Executed by `Hack_Supervisor` until Wednesday 08:00; results in the night log |
| [Morning regroup 2026-12-16](2026-12-16-morning-regroup.md) | Active | Users' decisions of the morning and the points to go through, with options and recommendations |
| [Code critique 2026-12-16](2026-12-16-code-critique.md) | Proposed | Critic's list of overcomplicated or data-fitted code with suggestions; owners decide per finding |
| [Night log 2026-12-16](2026-12-16-night-log.md) | Completed | Supervisor's log of the night: checks, decisions, results with times |
| [Track T: transformer](track-t-transformer.md) | In progress | Dense tip model; `t3_doubletip` running; next: radius from the dense map, val score |
| [Track T morning report 2026-12-16](2026-12-16-track-t-morning-report.md) | Final | Night runs, fair evaluation per class, radius vs the 18 nm bar |
| [Overview critique](2026-12-15-overview-critique.md) | Done | User decided 2026-12-15 what to adopt: see the overview's amendments |

## Ideas
Not planned yet. Pick up when useful.

- **PID feedback in the Auburn emulator** (2026-12-15, user). Now part of the
  [scan co-pilot overview](2026-12-15-scan-copilot-overview.md) (section "Simulator"); the notes here stay as detail.
  Hook DTM `real_PI` (numba port:
  `scripts/dt_server.py::patch_artefacts()`) into Auburn `simulate_scan` after tip dilation, before sensor noise,
  behind a flag (off = official-identical, bit-reproducible scans). Uses: more realistic training data, false-alarm
  test (gain ringing must not read as tip damage), 1.12 test images with known truth (gain sweep). Caveats: DTM
  gain scaled to Asylum (`I/1e4`), integral only, rings only with `dz > 0`; hidden 3.10 test set has no PID, so
  measure the score with the flag on and off.
- [track B: report text and public files](track-b-report-text.md) - draft text on the agent, file list for the public repo
- [submission video plan](2026-12-17-video-plan.md) - the submission video: final version 9 (done 2026-12-17), story, decisions, wording, method and checks

# Milestone plan: scan co-pilot, Tuesday afternoon to Thursday evening

Status: Active. Approved by the user on 2026-12-15 about 14:15 ("rest of the plan is good") with three changes, all
included here: the 1.12 experiment starts at once, an overnight mode is part of the plan, and new code goes into a
package folder. Work is organised in tracks with one orchestrating session each (see the rules).
Updated: 2026-12-15. Scope and reasons: [overview with amendments](2026-12-15-scan-copilot-overview.md),
[ADR-0003](../decisions/0003-scan-copilot-scope-and-working-mode.md). Review input:
[critique](2026-12-15-overview-critique.md), [novelty re-check](../concepts/novelty-claims-recheck.md).

## Objective and acceptance
Thursday evening we hand in: the official 3.10 table with the replay audit passed, a tip benchmark, a quality score
with its validation, the variable-speed demo, and one recorded end-to-end run, published from a tagged commit.
Each milestone ends with something that runs, a figure or number, a tag, and a merge session.

## Rules for every work package
- It can be handed to one agent session: it names what is built and when it counts as done.
- It owns its own files and does not edit files of another package.
- It ends with a self-check that prints "all checks passed", plus the shared end-to-end test.
- Its numbers enter a figure only after the coordinating session or a person has rerun them.
- Only a person or the coordinating session of that PC merges and pushes. At most two heavy jobs per PC at once.
- **Tracks, not persons** (user, 2026-12-15 about 14:35): the work is organised in tracks, each run by one
  orchestrating session whose name carries the track. People move between tracks as needed; both look after PC 3.
  Each track has a brief that is also its handoff page:
  [A: tip estimation and official scoring](track-a-tip.md),
  [B: simulator, control, viewer, agent layer](track-b-sim-control.md),
  [Q: quality score, 1.12](track-q-quality.md), [T: transformer](track-t-transformer.md).
  Where this plan says "A", "B", "Q" or "T", it means the track.
- **Machines** (names since 2026-12-15, same hardware): PC Tim (formerly "PC 1"), PC Nick (formerly "PC 2"),
  PC 3. Suggested homes: track A on PC Tim (Villarrubia was written there); tracks B and Q on
  PC Nick (the Nanosurf data and the simulator are there); track T on PC 3. Session names carry machine and
  track, for example `Tim-A-Tip`, `Nick-B-Sim`, `Nick-Q-Quality`, `PC3-T-Transformer`.
- A track session updates only its own track page. `current-task.md` stays the short shared entry point and is
  edited in merge sessions.
- Several sessions on one PC share one working copy. Each commits only its own files by explicit path; on each PC
  only one session at a time runs `/git-sync` (merge and push), on a person's request.
- The git index is shared too (user, 2026-12-15): never `git add` followed by a bare `git commit`, which sweeps in
  files another session staged. Always commit in one step with the paths named:
  `git commit -m "..." -- <own paths>` (after `git add -- <path>` only for new, untracked files of your own).
- Sync and env updates (user, 2026-12-15 19:20): the supervising session `Hack_Supervisor` may run `/git-sync` on
  PC Tim and may tell a track session on another PC to run it, without asking the user each time. Sync only when
  needed (another track needs the files, a milestone, the end of the day): tracks work on separate files and each
  sync costs time and tokens. Each session runs `conda env update -n microhack -f environment.yml` itself when
  `environment.yml` changed and no heavy job of its PC is running.
- Results are delivered for two cases (user, 2026-12-15 19:20): one under the organisers' hard constraints (for 3.10
  the false-alarm target of 5 %), one with the settings we consider best. No questions to the organisers about
  settings or alarm levels.
- New code lives in the package folder `copilot/`. `scripts/afm_sim.py` and `scripts/villarrubia.py` move there in
  P0.1; the older prototypes stay in `scripts/`.
- Human time is the scarce resource during the day: people decide, review and merge; sessions build. Compute is
  free at night: see "Overnight mode".
- Data sets are regenerated on each PC from seed lists kept in git (the generators are deterministic), so scans
  need no copying. The shared network drive is for what cannot be regenerated: trained models, overnight results,
  and a copy of the Nanosurf data.

## Milestone 0: foundations (Tuesday, until about 16:30)
- P0.1 Shared interfaces as code in `copilot/`, done together: line record, tip description, tip-to-shape
  function, event and tracker records, log file format, simulator step. Done when a tiny end-to-end test runs on
  both PCs (one simulated line goes through a dummy estimator into the log and the viewer reads it).
- P0.2 Unified simulator loop: **done** (`scripts/afm_sim.py`, self-check rerun on PC Nick, 2026-12-15).
- P0.3 PyTorch check on PC Nick, then `environment.yml`; set up PC 3 (same hardware: environment, repository, Auburn
  package, PyTorch check). Done when the check passes on each PC that trains.
- P0.4 Official scoring wrapper (A): run a detector through the official harness in one call with the replay
  audit on. Done when the baseline numbers are reproduced (38 of 40 missed, median 358 lines).
- P0.5 Data sets (A): seed lists for training, tuning and clean-scan calibration, kept away from the official
  validation seeds and from afMLevel data. Done when a script regenerates any scan from its list entry.
- P0.6 Questions to the organiser (person): blind-test download link (the challenge text has none), licence of the
  emulator code, whether tip shape and class count in the ranking. To Nanosurf at most one question (the user wants
  few): whether an intended quality order or good/bad labels exist for the 40 files. The names, the letters and the
  scan angle need no question. Sweeps of gain or speed on real silicon could come from our own AFM if wanted.
- Q1a Look at the Nanosurf data (`Roughness_silicon`, 40 `.nhf` files, arrived 2026-12-15; outside the repo):
  layout, metadata, what the file names mean, which controlled variations exist. Running (Opus subagent, PC Nick).
- Q1b Literature for the metric: why FRC was found problematic on AFM (Fechner 2009), alternatives, the earlier
  hackathon project H-061. Running (research subagent, PC Nick).
- Tag `m0`, merge session.

## Milestone 1: classical core, first official number, metric bench (Tuesday, until about 20:30)
- A1 Per-line measurements in numba: apparent tip radius, residual after removing the previous tip estimate, ghost
  signal at 5 to 40 nm offsets, forward/backward residual, share of lines without sharp features. Done when all run
  on a full scan in under a second and are plotted for one scan per damage class.
- A2 Tip-event detector: change detector on these measurements; threshold calibrated on many generated clean scans;
  no trigger before line 103 in official mode; damage class from how the tip changed; Villarrubia per segment for
  the final tip and surface. Done when it runs through the official harness and passes the replay audit.
- A3 Generate the first training and tuning scans with full truth (runs unattended).
- B1 Simulator completion: rough-silicon surface generator and the microstructure class, both through
  `afm_sim`. Done when each produces scans with truth, height and error channels for both directions.
- B1w WaveMode-like feedback option in the simulator (accepted by the user 2026-12-15; small, about 1-2 h): the
  feedback updates once per 10 kHz cycle on the peak deflection; the default mode stays bit-identical. Done when a
  simulated silicon scan matches the measured error spectrum and noise level of the Nanosurf data.
- B2 Log writer and viewer, first version: replays one logged scan with image, event curve and 3D tip.
- Q1c Metric bench (Q): sweeps of noise, gains, speed, vibration, drift and tip on rough silicon and one structured
  class with `afm_sim`; every candidate metric against the true image error. Done when the bench runs one small
  sweep end to end and prints a ranking; the full sweep goes into the night.
- Result: table "ours, baseline, do nothing" with missed scans, median delay, classification score, false alarms.
  Tag `m1`, merge, first trial run of publishing, then start the overnight jobs.

## Overnight mode (Tuesday night and Wednesday night)
Purpose: use three idle PCs and unattended sessions for work that needs compute or no decisions.
- Rules: every job is a script that can resume, writes a log and its results to the data drive, and has a time
  budget. Unattended sessions work only on their own files, never push, and leave a short report in the knowledge
  base. One person starts the jobs and writes down what runs where. The first merge session next morning (09:00)
  begins by reading the reports and rerunning the key numbers.
- Tuesday night, by priority:
  1. PC 3: transformer training data and a first training run (T1), if the data pipeline is ready; else scan
     generation for it.
  2. PC Nick: the full metric sweep (Q1c) and its ranking.
  3. PC Tim: thousands of clean generated scans for the threshold calibration, and a parameter sweep of the event
     detector on the tuning scans.
  4. Unattended sessions: review of the day's packages by critic agents; tests; viewer polish.
- Wednesday night, by priority:
  1. PC 3: second transformer run and the comparisons (stripe height, sine description).
  2. PC Tim: final evaluation runs for both result modes, with confidence intervals; regenerate all figures.
  3. PC Nick: second-tier experiments that are ready (gain tuning sweeps, real-data runs).
  4. Unattended sessions: README and write-up drafts, video storyboard, clean-clone test of the repository.

## Milestone 2: tracker, quality score, transformer (Wednesday 09:00 to 13:00)
- Morning check of the overnight results (30 min).
- A4 Tracker: segments between events, tip before and after, redo, memory across images in free mode, three states
  per stripe with the validity checks. Done when a scan with two events yields two events and three tips.
- A5 Detection per class: find where double tips and blunting are missed, improve the measurements. Done when the
  per-class table is in the knowledge base.
- Q1d Choose the general quality metric from the sweep ranking; it must not be cheatable by low gains or smoothing
  and must be able to say "mostly noise". Apply it to the Nanosurf data. Done when the choice and its evidence are
  filed and the Nanosurf files are ranked.
- B3 Tip part of the quality score: reference images with a fresh tip against the estimated tip, the three-step
  chain, check against truth on simulation.
- T1/T2 Transformer on PC 3: tip as a set of bumps, stripe plus about 130 lines of context, repeatability test on
  CPU, first accuracy number on the tuning scans.
- Result: tip accuracy per class (Villarrubia, ColabBTR), metric ranking, quality validation plot. Tag `m2`, merge.

## Milestone 3: control, agent layer, full demo (Wednesday 14:00 to 18:00)
- C1 Speed planner with fixed gains, goal from the chosen quality metric and the feedback error signal. Done when
  "scan time against image error" beats the best constant speed, and the false-alarm rate is measured with control
  on and off.
- M1 MCP server on top of the log file plus a command file, four tools (status, wait for event, set goal, act).
  Done when Claude Code runs the demo: tip event, quality below goal, exchange request, restart with a fresh tip;
  the same event with the "overview" goal leads to "continue".
- V1 Viewer, second version: follows a running scan and replays a finished one, true line timing, 3D tip, quality,
  messages.
- B4 Further sample classes: one large biomolecule, many small molecules.
- T3 Transformer against the classical system. Decision at 18:00 how it enters the results: main estimator, one
  more measurement for the detector, or outlook.
- Result: one recorded end-to-end run. Tag `m3`, merge, publish, start the overnight jobs.

## Milestone 4: second tier (Wednesday 19:00 to 22:00), each only after `m3`
Gain tuning with a ringing guard and re-tuning after a tip event; diagnostic cuts at chosen angles; contact-lost
mode and the "invalid data" message; own silicon scans and the open tip-wear set; lab-notebook entry by the agent
and scripted scenarios; learned tracker; learned quality estimate from the transformer. Tag `m4`, merge.

## Milestone 5: results and submission (Thursday)
- 09:00 to 12:00: morning check, fixes only; final numbers twice (under the task's rules, and freely with our own
  ideas); blind-test file if the package has arrived.
- 12:00 code freeze. 12:00 to 14:00: figures, README, summary text, publish from tag `final`.
- Afternoon: final test on a clean clone.
- Evening: video from replayed logs, two-page summary, submission.

## Never dropped
Official 3.10 table and the replay audit; tip benchmark with what exists; quality score with its validation; the
variable-speed demo; one recorded end-to-end run.

## Dependencies and evidence
- `afm_sim` exists and is verified; Villarrubia exists and is verified on both PCs (self-checks, 2026-12-15).
- PyTorch on PC Nick is unverified ([gotchas](../gotchas.md)); T packages wait for P0.3.
- Blind-test package: no link yet (P0.6).
- Per-PC data paths (Auburn package, Nanosurf data) belong in each PC's untracked `CLAUDE.local.md`.

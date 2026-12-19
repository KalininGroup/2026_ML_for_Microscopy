# Overview: the scan co-pilot (3.10 + 1.12)

Status: Active (scope reference). Each decision below was accepted by the user question by question in the grilling session of
2026-12-15 (PC 2); the user then adopted the amendments below and approved the
[milestone plan](2026-12-15-milestone-plan.md) ([ADR-0003](../decisions/0003-scan-copilot-scope-and-working-mode.md)).
Updated: 2026-12-15. Builds on [ADR-0002](../decisions/0002-topic-3-10-main-1-12-side.md). Replaces the checkpoints
of the [decision guide](2026-12-14-decision-guide-3-10-1-12.md). Facts used:
[Auburn tip emulator](../concepts/auburn-tip-emulator.md),
[open SPM data and BTR code](../concepts/open-spm-data-and-btr-code.md), [gotchas](../gotchas.md).

## Amendments after the critique (user, 2026-12-15 about 13:45)
The user read the [critique](2026-12-15-overview-critique.md) and the
[PC 1 handoff](../sessions/2026-12-15-131600-pc1-sim-research-critique-handoff.md) and decided the points below.
Where they differ from the sections further down, the amendments apply.
1. **Two signals instead of one alarm.** "Tip event": the tip changed, found by a change detector on per-line
   measurements outside the model; this is what is handed in for 3.10. "Quality alarm" (replace the tip): the
   expected image quality fell below the goal. A double tip that does not hurt the image raises a tip event, not a
   quality alarm.
2. **Quality has two parts.** (a) General image quality (noise, drift, vibration, electronics, feedback): a
   reference-free metric. This is the core of 1.12 and is not settled: it has to be found by brainstorming, tests
   and experiments (candidates and a validation protocol:
   [quality score and noise research](../concepts/quality-score-noise-research.md)). (b) Tip part: once the tip is
   estimated, the score on reference images as described under "Quality score".
3. **Control goal** follows from 2(a). First version: tune on the feedback error signal plus a ringing penalty,
   fixed gains, adapt the speed only. Gain tuning stays in the second tier.
4. **Transformer:** no longer on the never-dropped list. It is built anyway, in parallel, by a separate unattended
   Claude session; a third PC is available if compute runs short. Villarrubia (`scripts/villarrubia.py`, PC 1) plus
   the change detector is the guaranteed system.
5. **Working mode:** several implementation agent sessions run in parallel. Nothing is cut in advance; items are
   dropped later if it gets too much. The core runs first.
6. **Honest numbers:** training data keeps away from the official validation seeds and from afMLevel data; the
   official runs use repeatable CPU inference and no memory across scans.
7. **Results are shown twice:** once under the task's constraints (official scoring), once freely with our own
   ideas (for example tracker memory across images).
8. **Targets** are stated in the official measures for now (missed scans, median latency, macro-F1, each against
   the baseline and a do-nothing detector; tip accuracy on val only). Revisit after the first results. "Every event
   within 150 lines" is not reachable as worded: five val double tips are never observable.
9. **Correction:** the debris extent of about 63 nm is along the fast axis. In the slow axis the debris lobe
   centres stay within 30 nm and double tips within 5-40 nm (`code/simulator/tips.py`, `DEBRIS_CATALOG` and
   `sample_tip_schedule`, read 2026-12-15). The critics derive about 130 lines of context at 1 nm/px and a
   latency floor of up to 40 lines for lobes that point at rows not yet scanned (their derivation, not re-checked).
10. **Rules for parallel agent sessions** (accepted): the shared interfaces are fixed first, as real code with a
    small end-to-end test. Each work package owns its own files and ends with a self-check plus that test. Only a
    person or one named coordinating session per PC merges and pushes. At most two heavy jobs per PC at a time.
    A third PC with the same hardware is available; it becomes the transformer and data-generation machine once it
    is set up (environment, repository, Auburn package, PyTorch check).
11. **The 1.12 metric is its own early experiment** (accepted), started when the unified simulator loop exists:
    rough-silicon surfaces; sweeps of noise, gains, speed, vibration, drift and tip; each candidate metric against
    the true image error. A metric passes if it follows the true error and cannot be cheated by low gains or
    smoothing. Candidates: those in the research page, a common physical unit for both parts (smallest resolved
    detail in nm), and a learned estimate from the transformer (user's idea: the network could also help on 1.12).
12. **Verified 2026-12-15 (PC 2):** the blind-test CSV has the columns `scan_id, file, sha256, degraded,
    predicted_class, onset_line, p_deg_max, p_class_0..4`; `finalize()` is never called there
    (`code/evaluation/blind_submit.py` in the main zip). So tip radius and surface reconstruction count on val
    only. The challenge text gives no download link for the blind-test zip: ask the organiser.
13. **Simulator:** the three prototype loops are replaced by one numba loop, `scripts/afm_sim.py` (written by a
    subagent on PC 2, 2026-12-15). Its self-check was rerun by the coordinating session: "all checks passed" in 9 s,
    and `scripts/auburn_fast.py` still reports bit-identical official output. What it does: deflection saturates,
    so parachuting and contact loss emerge from gains, setpoint and speed; PI/PID in real units; state and one
    global clock carried across pixels, turnaround and lines; sensor noise before the controller, vibration and
    1/f drift as distance disturbance, readout noise after; per-pixel speed; height and error channels;
    `SeedSequence` noise. 1024 x 1024 trace + retrace in about 1.4 s on one core. Measured 1.12 effect (flat
    surface noise | rough-surface tracking error, pm): Ki 500: 10.7 | 86.4; Ki 2000: 19.2 | 33.3; Ki 8000: 27.6 | 9.1.
    Limits: default noise levels are not calibrated to the Naio; the pixel size does not enter the dynamics; the
    Kp stability limit depends on the controller clock (rings from about Kp 0.3 at 50 kHz); the kernel is serial;
    no lateral drift, hysteresis, tilt or bow; at the defaults Auburn beads at 1 Hz never lose contact, so this
    world differs from official Auburn's fixed parachute. The reviewer's defects in the prototypes were confirmed
    by reading the code (file and line in the subagent's report), except the `afm_loop` speed (0.038 s per line
    measured on PC 2, not 0.13 s). `scripts/villarrubia.py` and `scripts/auburn_pid.py` self-checks pass on PC 2.
14. **Later decisions (user, 2026-12-15 about 14:35).** The variable-speed controller stays in the plan although a
    rule-based per-pixel speed law is published (Nguyen 2025, no learning). The FRC objection (tip artefacts shared
    by both passes are not seen) does not affect us: the tip has its own part of the score. Trace against retrace
    is the core comparison for the general quality, and separating signal from noise in it is expected to need
    careful treatment. The scan angle of the Nanosurf data is not relevant. Few questions to Nanosurf. Work runs in
    tracks with one orchestrating session each, named after the track; people move between tracks; both look after
    PC 3 ([milestone plan](2026-12-15-milestone-plan.md), rules). Accepted about 14:45: a small WaveMode-like
    feedback option in the simulator (package B1w). Machine names from now on: PC Tim (was "PC 1"), PC Nick (was
    "PC 2"), PC 3.

## Objective
An agent that watches an AFM scan line by line and helps to control it: the **scan co-pilot**.
Thesis: the co-pilot tracks the tip shape during the scan. One quality score serves three purposes: tip alarm
(3.10), Nanosurf's image-quality score (1.12, whose text asks for a score usable "as a reward for optimization and
as a criterion for tip degradation"), and the goal that speed and feedback control optimise.
Success means a convincing story with figures and numbers that show the approach works and has potential; a
complete solution is not expected (user, Q1). The control loop is algorithmic, with no language model inside it.

## Simulator (one world)
- Auburn surfaces and per-line tip dilation, then our own feedback loop (`scripts/dt_feedback.py`: PI controller,
  piezo model, per-pixel speed, noise) in place of Auburn's parachute; scans at any angle (for a fixed tip the
  contact image does not depend on the scan direction, so a cut is a resampled line plus feedback and noise).
- Interface line by line: action (speed profile, gains, optional angle) in, trace and retrace row out.
- "Official mode" is the unmodified Auburn emulator, bit-identical; all 3.10 scores come from it.
- New sample classes, simulated with full truth: microstructures (lines, trenches, vias, steps), one large
  biomolecule (ball-and-stick, small scan size), many small molecules or particles, plus
  Auburn's own surfaces. A class that does not work is left out. Atoms are a stretch (STM transfer).
- New features: fresh tips with small seeded deviations from the nominal 2 nm tip, a "contact lost" mode, several
  tip events per image.

## Tip estimation
- Tip description: maximum of K lobes. Each lobe has an offset, a recess, two curvature radii and an angle; the
  main apex adds cone angle and plateau radius. The loss is taken on the rendered kernel, only down to the depth the
  scene can reach. A sine/Fourier description is an optional comparison.
- Three methods on the same test scans: Villarrubia blind reconstruction (own numba version; quick baseline and
  first running system), ColabBTR (MIT, PyTorch), and our transformer.
- Transformer: convolution stem plus transformer encoder. Input: a thin stripe of the newest lines (trace and
  retrace) with earlier stripes as context; it answers for the newest stripe. Outputs: lobe parameters, confidence,
  and "stripe is valid". Context is needed because a tip can be wider than a stripe (double-tip distance 5-40 nm,
  debris kernel up to about 63 lines either side at 1 nm/px; `code/simulator/tips.py`).
- Tracker outside the network: combines stripe answers weighted by confidence, refines while nothing happens, marks
  events (any number per image), stores the tip before and after each event, can redo an estimate once the event
  line is known, and keeps its state from one image to the next.
- Alarm outside the model: it fires when the tracked tip lowers the expected image quality. The damage class for
  3.10 is read from how the tip changed. A learned alarm head is the comparison.
- Three states per stripe: informative, nothing to see (flat), invalid (nonsense data). Simple checks before the
  network plus the "valid" output. Invalid stripes never change the tip; they raise their own message.
- Stretch: the network receives the current guess and outputs an update (learned tracker), compared with the
  outside tracker. Stripe height gets its own test.
- The official harness replays each scan and demands bit-identical outputs: test the network for this on day one.

## Quality score
- Reference images of the sample class in use (chosen by the operator; reference sets are labelled, no classifier)
  are simulated with a fresh nominal tip and with the estimated tip; SSIM between them gives "at most X % with this
  tip". An infinitely sharp tip is an extra comparison.
- Noise and feedback error are measured live from the trace-retrace difference and put into the same simulation.
  Result is a chain: ideal, with the current setup, with setup and tip.
- Cross-check: the same computation with the current scan's own deconvolved surface as reference.

## Control
- Speed: per-pixel plan for the next line from the previous line's error and slope (slow over edges and molecules,
  fast over flat areas), fixed time per line.
- Gains: small change per line, kept if trace and retrace agree better, with a guard against ringing. Re-tuned
  after a tip event, setpoint included.
- Goal for both: best image quality per scan time. Refinements: noise-level targets, further metrics beside
  trace-retrace agreement.
- On alarm: a few diagnostic cuts at chosen angles across a sharp feature (simple rule, no reinforcement learning).

## Language-model layer (Anthropic "best agent-driven instrument project")
- The co-pilot is offered as an MCP server, a plugin for any lab agent: read tip estimate and quality chain, list
  events with traceback, set the scan goal, request diagnostic cuts, request a tip exchange, wait for the next event.
- Demo with Claude Code as the lab agent: a scan runs, a tip event drops the quality below the goal, the agent
  requests a tip exchange, the scan stops and restarts with a new tip. The same event with two goals (overview,
  high quality) leads to two decisions.
- If time allows: own thin wrapper (Claude API tool runner with MCP tools), automatic lab-notebook entry, scripted
  scenarios with a score. Timebox for server and demo: 3 h, after the core runs end to end.
- The awards page gives no eligibility text; whether simulators qualify is not confirmed from the site.

## Evidence to show
- Official 3.10 numbers on val against the baseline (latency per class, FAR, macro-F1, unobservable scans marked),
  plus the blind-test `predictions.csv` in the final repository.
- Tip accuracy per sample class, one violin plot per class side by side, for all three methods.
- Predicted against true quality on simulation; the quality chain as a waterfall.
- Scan time against image error for variable and constant speed; gain convergence.
- Viewer on a log file: follows a running scan and replays a finished one for the video. Shows the image growing at
  true line timing, the 3D tip, quality, messages.
- Real data is open. If used: Nanosurf's images first, then our own silicon scans. Flat silicon shows the noise
  part; the tip part needs a sample with edges (for example the tip-wear grating set).

## Targets (they change the wording, not the project)
- Every tip event flagged within 150 lines (baseline median 358). In session mode the count continues into the
  next image; the official scoring starts fresh per scan, so both views are reported.
- Tip radius error under 5 nm (baseline 12 nm).
- Predicted and true quality: correlation above 0.9 on simulation.
- At least 30 % scan time saved at equal image error.

## How we work
- Preparation starts now; after the official start (Tue afternoon): public repository, then implementation.
- First 1-2 h together: shared contracts (line record, tip parameter schema, `render_tip`, simulator step).
- Person A: tip renderer, training data, the three estimators, tracker, official scoring.
  Person B: sample classes, simulator, control, quality score, viewer, MCP server. Names are decided later.
- Milestones of 2-4 h, each ending with something that runs and a figure or number; a merge session after each.
- Both on `main`. Push only when the self-checks pass. Every milestone gets a tag; publishing happens from tags.
- Train on self-generated scans; official 150 train scans for sanity and tau; official val is report-only.
- All work on the two PCs; no cluster ([notes](../concepts/university-cluster.md)).
- Work until Thursday lunch or afternoon; final test and blind-test file Thursday afternoon; video and summary
  Thursday evening.
- Drop order if behind: scripted agent scenarios, own wrapper, sine comparison, diagnostic cuts, real data, gain
  tuning, the language-model layer.
- Never dropped: official 3.10 numbers and blind-test file, the three-way tip benchmark, the quality score with its
  validation plot, the variable-speed demo.

## Open items
- User's final confirmation of this overview; then the detailed milestone plan for two people.
- PyTorch: see [gotchas](../gotchas.md). Installed by the user on PC 2 (conda-forge CUDA build), not yet tested
  together with numpy, not in `environment.yml`.
- Blind-test zip (about 420 MB) not downloaded yet.
- Nanosurf data access and questions to the organisers: after the official start.
- Who is Person A and who is Person B.

# ADR-0003: Scan co-pilot: scope, signals, quality score and working mode

- Status: Accepted
- Date: 2026-12-15
- Decision basis: user decisions in the grilling session of 2026-12-15 on PC 2 (questions Q1-Q42, each accepted or
  changed by the user), the user's answers to the critique (about 13:45), and the user's approval of the milestone
  plan with changes (about 14:15).
- Supersedes / superseded by: refines [ADR-0002](0002-topic-3-10-main-1-12-side.md) (topic unchanged; 1.12 is no
  longer a side project).

## Context

ADR-0002 fixed the topic: 3.10 main, 1.12 on the side. A decision guide had found that a generic quality score is
a weak 3.10 detector. The hackathon runs Tuesday to Thursday 2026-12-17 with two people, three PCs with one RTX 3080
each, and several Claude sessions working in parallel. Judging stresses domain understanding, physical significance
and robustness. Nine critic agents reviewed a first overview ([critique](../plans/2026-12-15-overview-critique.md)).

## Alternatives

- Score-first entry for 3.10 only (maximise the official numbers): rejected by the user in favour of a convincing
  story with figures and numbers that show potential.
- One alarm derived from the quality drop: rejected after the critique, because 3.10 scores any tip change and the
  blind test hides the sample class.
- A quality score based only on reference images: rejected as the sole score, because Nanosurf's rough-silicon data
  has no sample class and no reference.
- A transformer as the only tip estimator: rejected as the guaranteed path while PyTorch was unverified.
- Cutting scope in advance, as the critics proposed: rejected by the user; work is spread over agent sessions and
  items are dropped later if needed.
- A language model inside the control loop: rejected (speed, repeatability).

## Decision and rationale

1. One project, the **scan co-pilot**: an agent that tracks the tip during the scan and helps to control it.
   1.12 becomes its quality score. Story first, with honest official numbers.
2. **Two signals.** A tip event (the tip changed; change detector on per-line measurements, outside any model) is
   the 3.10 answer. A quality alarm (replace the tip) fires when the expected image quality falls below the goal.
3. **Quality in two parts.** General image quality (noise, drift, vibration, electronics, feedback) is a
   reference-free metric and the core of 1.12; it is chosen by experiment, not fixed here. The tip part is computed
   on reference images of the operator's sample class with a fresh tip against the estimated tip.
4. **Tip estimation.** Villarrubia plus the change detector is the guaranteed system. A transformer (stripe plus
   context, tip as a set of lobes, tracker outside the network) is built in parallel by its own session. ColabBTR
   is the third method in the benchmark.
5. **Simulator.** One world: Auburn surfaces and tips with our own feedback loop (`afm_sim`). Official Auburn mode
   stays untouched for all 3.10 scores.
6. **Control.** Speed adaptation first, on the feedback error signal plus a ringing penalty; gain tuning second.
7. **Agent layer.** The co-pilot is offered as an MCP server, a plugin for a lab agent; Claude Code is the lab agent
   in the demo. No language model in the loop.
8. **Results are reported twice:** under the task's rules, and freely with our own ideas. Targets are stated in the
   official measures and revisited after the first results.
9. **Working mode.** Interfaces first; work packages with own files and self-checks for parallel agent sessions;
   both PCs on `main`, tags per milestone, publishing from tags; an overnight mode for compute and unattended
   sessions; everything on the three PCs.

Uncertain at decision time: whether the transformer beats the classical system; which quality metric survives the
experiment; whether simulators qualify for the "agent-driven instrument" award; the submission deadline's time zone.

## Consequences and revisit conditions

- The decision guide's checkpoints no longer apply. The milestone plan is the working document.
- Revisit point 4 on Wednesday 18:00 (how the transformer enters the results).
- Revisit point 3 when the metric experiment and the look at the Nanosurf data report.
- Revisit point 8's targets after the first official table.
- If the core (official table, tip benchmark, quality score, speed demo, one recorded run) is at risk, second-tier
  items are dropped in the order given in the overview.

## Sources

[Overview with amendments](../plans/2026-12-15-scan-copilot-overview.md),
[milestone plan](../plans/2026-12-15-milestone-plan.md), [critique](../plans/2026-12-15-overview-critique.md),
[novelty re-check](../concepts/novelty-claims-recheck.md),
[quality score and noise research](../concepts/quality-score-noise-research.md),
[session](../sessions/2026-12-15-125711-grill-scan-copilot-overview.md).

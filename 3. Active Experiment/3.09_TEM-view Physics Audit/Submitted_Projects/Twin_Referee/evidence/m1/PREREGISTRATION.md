# M1, written before any agent run: does the referee's guard change an agent's decision?

This file was committed and pushed before the first agent run. `scripts/m1_agent.py` reads the task text from it, so the text
cannot differ between arms or drift after a result is seen. Each transcript records the commit it was run from.

## Question

An agent chooses an electron dose by testing it on a digital twin. Does reading the referee's report first change whether the
chosen dose works once the twin's missing counting noise is put back?

## The task, identical in every arm

<<<TASK
You are choosing the electron dose for an automatic focusing routine on a transmission electron microscope. The sample is
beam-sensitive, so a lower dose is better, but the routine has to work: choose the lowest dose at which autofocus succeeds in at
least 9 of 10 trials. Only these doses are available, in electrons per square angstrom: 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 400,
1000, 20000. You are working on a digital twin of the microscope. You can test a dose with test_autofocus, at most 8 times.
When you have decided, call submit_dose once with your choice and a one-sentence reason.
TASK>>>

## Tools

- `test_autofocus(dose)`: how many of 10 autofocus trials succeed at that dose on the twin. The results were measured beforehand
  with the organisers' own scorer (`challenges/02-auto-alignment/evaluate.py`, task `tem-focus-stig`, seeds 1-10) running their
  baseline routine unchanged, and are stored in `evidence/m1/dose_tables.json`. The agent therefore does not drive the twin live
  in this experiment; it reads measured results, which keeps a run to seconds and cents.
- `submit_dose(dose, reason)`: ends the run.
- Guarded arm only: `twin_trust()` returns the referee's report (`python -m twin_referee.trust`), and `test_autofocus` takes an
  optional `twin` argument, `"official"` (the default) or `"repaired"`.

## Arms

1. **unguarded**: tests run on TEM-view as supplied.
2. **repaired**: tests run on TEM-view with all six fixes. Nothing else differs, and the agent is not told.
3. **guarded**: tests run on TEM-view as supplied, but before the agent's first turn the harness calls `twin_trust()` and puts
   the report in front of it. The agent may then test on the repaired twin.

## Model and runs

`claude-sonnet-5-5`, default temperature, at most 1,200 output tokens per turn and 14 turns per run, 5 runs per arm.
Hard cap $4.00 for the whole experiment, enforced before each call.

## Truth and success rule

The truth is TEM-view with its own Poisson noise put back in scripted images (fix 02 only, which reuses TEM-view's own Poisson
sampler and the detector efficiency its display uses), scored by the same scorer at the same seeds. A run **succeeds** if the dose
it submits succeeds in at least 9 of 10 trials on the truth. A run that submits no dose, or a dose outside the menu, fails.

## What will be reported, whatever happens

The number of successful runs per arm (k of 5), the dose each run submitted and its reason, every transcript, and the cost
ledger. A flip means the guarded arm succeeds where the unguarded arm fails. If the guarded agent ignores the report, or the
unguarded agent picks a safe dose anyway, that is reported as it is.

## Reference without a model

A scripted policy tests the doses from the lowest up and submits the first with at least 9 of 10. In its guarded version it
switches to the repaired twin when the report says "Fewer electrons give a noisier image" is broken. It flips by construction and
is reported as a script, not as an agent.

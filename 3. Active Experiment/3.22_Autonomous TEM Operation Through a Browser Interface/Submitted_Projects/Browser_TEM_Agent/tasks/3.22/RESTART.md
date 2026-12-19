# 3.22 · Operate the UCF virtual TEM through its visible controls and verify a microscopy goal

Prepared 17 December 2026 for a later T3 launch on **Karla · personal Codex · Astra 6.2 · High reasoning · Fast service**. Fabijan delegated the scope choices below during batch preparation. [Batch instructions](../../shared/FABIJAN_PREPARED_2026-12-17.md)

## Organizer question and inputs

The public UCF TEM twin and its normal operator controls are the input. The organizer directs participants to Chase Brown in Slack. The task-specific scenario question had no verified answer. The organizer requests a runnable agent and a short demonstration with visible goal verification.

[Organizer problem pool](../../shared/brief/problems.md) · [Organizer source](https://cab-ucf.github.io/tem/) · [Supporting release](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/3.%20Active%20Experiment/3.22_Autonomous%20TEM%20Operation%20Through%20a%20Browser%20Interface) · [Task Slack](https://mic-hackathon.slack.com/archives/C0CS8E98YEP/p1797336759095549)

## Earlier work and team restrictions

The M5 was used for browser probes and the mini kept recordings. Karla previously had no recording cache. Nine of ten recorded attempts passed. A patched reader passed 23/29 exposed screen tests with zero false completions on that panel. Separate synthetic stress cases still produced false successes. The offline-only rule and 16-start, 45-minute allocation belonged to the old run. [Prior evidence and code](RESULTS.md)

## Decisions for the worker

Use the running virtual microscope. Start with the documented gold high-resolution TEM scenario and read the actual goal and tolerances from the UI at reset. Include a fresh start and recovery from a reversible wrong adjustment. The licensed virtual simulator is the target environment.

Run the browser on Karla through ordinary screenshots, keyboard and pointer input. Choose each next action from visible feedback. Record scenario, controls, before/after screenshots, camera or Fourier view and the separate visible goal panel. Verify focus against the goal and a physical readout. Preserve failed setups and stale banners in the denominator. Where rendering fails, report that dependency and exercise the recorded path separately.

## First review and final deliverable

Return a short recorded sequence with the goal, an adjustment, an observed failure or wrong turn, recovery and outcome. Deliver runnable launch and replay commands, one continuous demo, action trace and fresh-run results with visible evidence.

Load be-delusional and use Hillclimb on the organizer outcome. Compare to the fixed baseline and independently replay frozen outputs on untouched cases where available. If all cases have prior exposure, report it. The first review is a progress update. Continue through the agreed deliverable.

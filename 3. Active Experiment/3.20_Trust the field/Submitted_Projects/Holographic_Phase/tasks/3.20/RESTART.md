# 3.20 · Decide when a holographic phase or gradient measurement deserves another acquisition

Prepared 17 December 2026 for a later T3 launch on **Karla · personal Codex · Astra 6.2 · High reasoning · Fast service**. Fabijan delegated the scope choices below during batch preparation. [Batch instructions](../../shared/FABIJAN_PREPARED_2026-12-17.md)

## Organizer question and inputs

The public DL4EM starter supplies a simulator with known truth, a Fourier baseline and acquisition replay. The main Zenodo release lists Extracted.zip, GaAs.7z and four vacuum dose/mode archives. Optional YIG and magnetite releases include experimental DM4 files. The task-channel participant results are independent context.

[Organizer problem pool](../../shared/brief/problems.md) · [Organizer source](https://github.com/DL4EM/michack3-trustworthy-holography) · [Supporting release](https://zenodo.org/records/22226804) ([file inventory](https://zenodo.org/api/records/22226804)) · [Task Slack](https://mic-hackathon.slack.com/archives/C0CRZ9ABG31) · [YIG](https://zenodo.org/records/15222400) ([file inventory](https://zenodo.org/api/records/15222400)) · [Magnetite](https://zenodo.org/records/21108532) ([file inventory](https://zenodo.org/api/records/21108532))

## Earlier work and team restrictions

Mini and Karla replayed experimental magnetite minus stacks of 30 two-second frames. Their 15/15 split shares the same acquisition. On a synthetic panel with matched exposure and half accepted, the reference-aware policy accepted 39 wrong phase results versus 44 for noise, while a gradient comparison worsened by 53.6%. All 22 accepted invisible-bias cases failed. The internal 5% balance rule and 24-start, 90-minute allocation come from earlier experiments. [Prior evidence and code](RESULTS.md)

## Decisions for the worker

Cover phase and gradient reliability together, with accept, reacquire and failure decisions. Use organizer simulations for absolute truth and experimental pairs or repeated stacks for consistency and failure analysis. Count both object and reference exposures.

Inventory all three releases. Identify object, reference, dose, mode and true repeats before replay. Compare against fixed-frame averaging at matched exposure and spatial resolution. Measure errors, interval coverage and widths, wrong accepts, accepted coverage and cost. Stratify by failure class and identify biases missed by confidence estimates. Single object/reference pairs support diagnostics only. Quantify experimental repeatability within or across acquisitions according to actual group identity.

## First review and final deliverable

Show one justified accept and one confidently wrong result with phase, gradient and confidence overlays and their frame costs. Deliver a runnable notebook, per-case decision traces and separate experimental diagnostics and known-truth results.

Load be-delusional and use Hillclimb on the organizer outcome. Compare to the fixed baseline and independently replay frozen outputs on untouched cases where available. If all cases have prior exposure, report it. The first review is a progress update. Continue through the agreed deliverable.

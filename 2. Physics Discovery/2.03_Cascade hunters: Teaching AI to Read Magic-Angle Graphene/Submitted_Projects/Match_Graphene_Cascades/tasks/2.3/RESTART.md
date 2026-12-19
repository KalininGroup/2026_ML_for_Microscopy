# 2.3 · Infer graphene parameters and explain where the real spectra depart from theory

Prepared 17 December 2026 for a later T3 launch on **Karla · personal Codex · Astra 6.2 · High reasoning · Fast service**. Fabijan delegated the scope choices below during batch preparation. [Batch instructions](../../shared/FABIJAN_PREPARED_2026-12-17.md)

## Organizer question and inputs

Cascade Hunters supplies 86 theoretical templates, QMC references, an open IPT simulator, 60 public development cases, 240 unlabelled pseudo-experiments and three published experimental comparisons. Wong and Oh refer to the same device. The host confirmed the prize task includes both pseudo-experiments and real data.

[Organizer problem pool](../../shared/brief/problems.md) · [Organizer source](https://github.com/omniscale-ai/cascade-hunters) · [Supporting release](https://huggingface.co/datasets/omniscale-ai/cascade-hunters) · [Task Slack](https://mic-hackathon.slack.com/archives/C0CTN6TAUL8/p1797413172649819) · [IPT simulator](https://github.com/omniscale-ai/tbg-ipt)

## Earlier work and team restrictions

The mini and Karla reproduced 120/120 weighted and 60/60 exact on the original public development set for both the fixed and tuned approaches. The three experimental residuals lay beyond the simulated development range. Frozen old IDs and 12 starts in 60 minutes were internal limits. [Prior evidence and code](RESULTS.md)

## Decisions for the worker

Address both organizer deliverables. Pin the current release and distinguish original, replaced, labelled and blind IDs. Keep sample angles in published metadata out of blind fitting until predictions are frozen. Carry parameter ambiguity into the real-data interpretation.

Infer twist angle, screening and coupling ratio where identifiable. Compare an explicit nearest-template baseline with the developed method. Explain cascade resets, branch energies and the filling ranges that constrain each fit. Compare IPT and QMC references, assess the paired publications on one device, and show where theory misses observations. Score development only against public labels. Prepare predictions for the requested unlabelled roster.

## First review and final deliverable

Show one hard development example and a real spectrum beside its best fits and structured residuals. Deliver the organizer-format prediction table, parameter uncertainty, three experimental comparisons and reproducible code. Leave organizer scoring and external submission to their respective owners.

Load be-delusional and use Hillclimb on the organizer outcome. Compare to the fixed baseline and independently replay frozen outputs on untouched cases where available. If all cases have prior exposure, report it. The first review is a progress update. Continue through the agreed deliverable.

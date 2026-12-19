# 1.24 · Recover defect and local-background current across both fields and sweep directions

Prepared 17 December 2026 for a later T3 launch on **Karla · personal Codex · Astra 6.2 · High reasoning · Fast service**. Fabijan delegated the scope choices below during batch preparation. [Batch instructions](../../shared/FABIJAN_PREPARED_2026-12-17.md)

## Organizer question and inputs

UC Merced supplies four sets of 82 raw IBW scans plus rendered references. Sets 1 and 2 revisit two defects in an 85 × 85 nm field. Sets 3 and 4 revisit one defect in a 10 × 10 nm field. Each field is swept in both directions in 0.1 V steps between −2 and +2 V with duplicate scans. The numbered Slack channel added no files or instructions.

[Organizer problem pool](../../shared/brief/problems.md) · [Organizer source](https://github.com/joshers1998/MicroscopyHackathonProblem2026_UCMerced) · [Supporting release](https://ucmerced.box.com/s/spb7ag52o64ahdscqbahuyvs6evp7nsm) · [Task Slack](https://mic-hackathon.slack.com/archives/C0CSFTMBJ8Z)

## Earlier work and team restrictions

Work spanned the laptop, mini and Karla. Earlier recovery counted 243 of 328 scans. The first 82 were complete. On 45 shared trace pairs assignment had repeat error 0.09021 nA, versus 0.10058 and 0.10302 for the comparison methods. Repeats cannot establish identity at an invisible bias. Keeping the second field sealed indefinitely and limiting the run to 16 starts and 55 minutes were team choices. [Prior evidence and code](RESULTS.md)

## Decisions for the worker

Use all four sweeps. Primary output is current versus voltage for individual defects and nearby background, with explicit ambiguity. Treat reverse sweeps as paired observations of the same defects. Keep differential conductance secondary.

Reconcile the 328 expected IBW files against Box and record any missing or corrupt wave. Read channel labels, scan direction, acquisition notes, current units and voltage from native files. Estimate drift with topography where available and quantify registration error independently of current contrast. Detect without a list of defect locations or preferred voltages. Compare assignment to the prior trackers on identical cases, using repeats and return sweeps to check identity and hysteresis. Show gaps when contrast or identity is insufficient.

## First review and final deliverable

Return raw and aligned crops, a defect and local-background I–V curve with both repeats, and an ambiguous or missed point. Deliver transforms, tracks, background selection, per-sweep curves and a coverage table for each field.

Load be-delusional and use Hillclimb on the organizer outcome. Compare to the fixed baseline and independently replay frozen outputs on untouched cases where available. If all cases have prior exposure, report it. The first review is a progress update. Continue through the agreed deliverable.

# 2.5 · Generate a full atomic-resolution TEM image from a specimen description

Assigned to wave 3 on **Slavica · personal Codex · Astra 6.2 · High reasoning · Fast service**. Fabijan delegated the scope choices below during batch preparation. [Batch instructions](../../shared/FABIJAN_PREPARED_2026-12-17.md)

## Organizer question and inputs

The organizer advertises 54,400 NeXus patches over 17 specimen types, with object descriptions, mesoscale exit wave, thickness, class maps, optics and multislice targets. The NOMAD anonymous raw directory listed 17 specimen folders, 800 NeXus files per folder (13,600 listed files), totaling about 38.1 GB with the root README. A direct FeOx patch returned HTTP 200 and HDF5 signature bytes. That establishes access to one file header. Full file coverage and contents remain to be verified on Slavica. The task Slack channel supplied no additional release.

[Organizer problem pool](../../shared/brief/problems.md) · [Organizer source](https://github.com/christophys/MLM3_Challenges/tree/main/tem_hrtem_surrogate) · [Supporting release](https://nomad.physik.hu-berlin.de/nomad-oasis/api/v1/uploads/i_n2aBjSSZS7o2lFk0Q63A/rawdir) · [Task Slack](https://mic-hackathon.slack.com/archives/C0CSG365KPT)

## Earlier work and team restrictions

Earlier Karla and Slavica experiments used local simulation, four film-only calibration patches and synthetic controls. Full-frame 0.33875 versus tapered 0.33862 established no object-resolution gain. The old CPU limits, GPU restriction and four-patch scope were internal. The earlier conclusion that NOMAD files were inaccessible is superseded. [Prior evidence and code](RESULTS.md)

## Slavica handoff

The GPU handoff under `~/Documents/mic3-runs/gpu-handoff-20261217` includes the shared briefs, the published NOMAD file list, an organizer sample and the Karla history under `history/karla-2.5`. Slavica also has its earlier run under `~/Documents/mic3-runs/2.5/20261216T235732Z`. The current listing totals 38,118,714,467 bytes of NeXus files. The Karla history includes 2,064 files matching release names and byte lengths. Validate their identity on intake and fetch remaining released inputs directly on Slavica. Keep synthetic and previously exposed inputs labeled as such.

## Decisions for the worker

Make generate(description) the primary track. Cover all 17 specimens. Keep enhance(image, meta) secondary. Prioritize a correct, measurable object or crystal result alongside the film control.

Inventory all organizer files and their sizes and datasets, including any gaps relative to the advertised total. Split by realization before extracting patches. Use only inputs available to the description interface at inference. Produce a seamless 1024 × 1024 frame, compare to mesoscale and the fixed full-frame baseline using the organizer CLI, and report resolution or film-spectrum terms, seam penalties and the mean across specimens. Measure all patch calls, assembly, full-frame time and peak memory against multislice on like hardware.

## First review and final deliverable

Show one held-out object-bearing specimen and one film example with reference, baseline, prediction and seam close-up. Deliver the runnable interface, manifest, results for each specimen, timing and memory. Report missing realizations and unresolved gains explicitly.

Load be-delusional and use Hillclimb on the organizer outcome. Compare to the fixed baseline and independently replay frozen outputs on untouched cases where available. If all cases have prior exposure, report it. The first review is a progress update. Continue through the agreed deliverable.

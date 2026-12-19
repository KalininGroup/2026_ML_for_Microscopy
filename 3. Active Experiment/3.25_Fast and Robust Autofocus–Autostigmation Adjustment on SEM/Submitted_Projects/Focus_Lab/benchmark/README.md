# Travel Limits | Challenge 3.25

What happens to SEM autofocus and astigmatism correction when a movement request reaches the end of the recorded volume? This is a simulator diagnostic. The released actor saw all volumes in training. There is no claim of performance on unseen materials or a physical instrument.

## Earlier pilot

The replay always uses a hard limit. The setting controls both tables below it. Compare each start using its field and three starting coordinates. With a hard limit, 84 baseline timeouts became correct stops and five became wrong stops after immediate reversal. Against retry, reversal converted three wrong stops and two timeouts into correct stops. Five improvements over retry came from only three of eight fields. In the margin setting all three actor variants gave identical outcomes.

The new [paired outcome table](Paired%20outcomes.csv) repeats each start for two baselines. Do not count these rows as independent trials. This comparison and the labels were added later using the earlier pilot. The video and PDF predate this change. This is a fixed policy with a feedback rule.

## Start here

1. Open [the policy comparison](Compare.html) to inspect the paired pilot and the field 26 example. Watch [the silent video](Project%20video.mp4) for a replay of actual recorded images or read the [two-page summary](Scientific%20summary.pdf).
2. View the [primary pilot table](screen/pilot-run/overall.csv), [field contrasts](screen/pilot-run/contrasts.csv), [protocol](screen/Pilot.md) and [wider-step control](screen/sensitivity-results.json). The main comparison uses the same 64 sampled offsets in each of eight known fields. The initial screen covers 4,096 episodes. The later wider-step check reuses the starts for 1,024 more. These are exploratory analyses dated 15 December 2026 before launch.
3. The [earlier range viewer](evidence/sem/Open.html) and [start distribution viewer](Starting%20positions.html) use a different experiment of 21,952 episodes with up to 25 images. That study compares nested 7³ and 9³ hard limits. Keep its outcomes separate from the 50-image comparison.

## Verify the archived results

Extract the ZIP to a short writable path. From the directory of this README run CPython 3.12 without optimization. No network, external data or optional packages are necessary for the recorded movement checks. The command verifies the manifest, checks the earlier trajectory package, retraces the pilot using movement vectors, recomputes the classical search reachability bound and verifies the wider-step comparison. Use a working copy because the checks regenerate several outputs.

```powershell
python -I -B verify.py
```

The implementation uses a custom feedback wrapper around the fixed plain47 ONNX model. The two guards act only when the simulator executes no movement. For the retry controller the first block can force a repeat. A second block can force a reversal. The 589 blocks in the hard-clamp arm led to 293 repeats, 290 reversals and six episodes with no step left. No guard was activated under the default synthetic margin. The first classical search could not reach the origin from some initial coordinates within the cap. The separate post hoc control uses coarse-to-fine probes. Neither comparison establishes a best controller family.

## Replay from the original micrographs

Use [SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491). Set SEM_DATA to the extracted folder containing volumes.csv and vol_01 through vol_40. Install [the numerical requirements](evidence/sem/requirements.txt). The full upstream code used in the pilot is in screen/evidence/upstream. The Windows study used an existing matching runtime. Another operating system or library stack can change individual decisions.

```powershell
python -m venv .venv
$py = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $py -m pip install -r evidence/sem/requirements.txt
$env:SEM_DATA = Read-Host 'Directory containing volumes.csv'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
Set-Location -LiteralPath 'screen'
& $py -I -B screen.py all Pilot.json replay
& $py -I -B recount.py replay
```

Use a new output directory each time. Compare replay/overall.csv and replay/by-volume.csv with the archived pilot-run tables. To reproduce the sensitivity analysis in a fresh directory, copy screen.py, sensitivity.py, sensitivity_check.py, Pilot.json, evidence/ and pilot-run/ there. Run sensitivity.py and then sensitivity_check.py there with the same environment. The original sensitivity output must remain outside that new directory. For the separate 25-image study follow [its README](evidence/sem/README.md).

The original pilot lock retains a digest for a private planning note that is omitted from this public-facing copy. The packaged replay_actions.py explicitly skips just that private note and checks the supplied code and protocol hashes. Files.json covers every distributed file except itself. The unmodified upstream code and original controller weights are retained.

## Sources and contribution record

Kevin Zhang and colleagues, [SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The video uses recorded field 26 frames, annotations and derived movement logs. [Source revision 95d5048](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350), [MIT license](screen/evidence/upstream/LICENSE). The wider-step analysis came later. The older study README refers to the review status when it was written.

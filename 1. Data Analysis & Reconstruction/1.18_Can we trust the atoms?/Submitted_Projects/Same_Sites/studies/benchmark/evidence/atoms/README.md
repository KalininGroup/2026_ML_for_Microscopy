# Same Sites · Challenge 1.18

Start with [the offline report](Open.html) or open the [executed notebook](<Same Sites.ipynb>). Extract this folder before running code. A viewer can read the report without Python. This is a private, pre-launch study. Do not represent it as work begun at launch. Nothing here was submitted. Confirm eligibility before reusing this work in an entry.

## What the evidence supports

On the ten annotated experimental images, smoothing moved the 649 columns found twice closer to their references on average, from 0.403 to 0.258 px. The number of available reference distances fell from 482 to 455 of 514. All ten smoothed frames met the F1 threshold. They cannot establish whether a warning can detect failed frames in a microscope.

On the synthetic test, agreement retained 3,597 passes instead of 3,521 at the same budget of 3,636 images. This cleared the prespecified primary test against starter confidence. Count difference retained 3,599 passes. The data do not support claiming an advantage over that simpler method. A nonzero-pixel control retained 3,597. The control is sensitive to data encoding.

The boundary pattern was found after examining the cases. All 51 unmatched smoothed detections in experimental frames had an unmatched raw counterpart. Each was within two pixels of an outermost pixel center. Blindly removing this strip would discard a match as well. A plausible next study would obtain independently annotated, larger fields with context beyond each crop. The current images cannot distinguish a truncated column from a labeling convention or a false response. Do not tune a filter on them and advertise a new test result.

## Contents

- [Protocol](Protocol.md) documents validation. [Confirmation](Confirmation.md) fixes the final comparison and its limits. [Local lock](frozen.json) records the code, development receipts and time. The primary method follows the earlier paired review. Claude did not see or verify the new outcomes.
- [Synthetic predictions, compressed](results/ladder/predictions.csv.gz) and [experimental predictions](results/experimental/predictions.csv) include every frame. Choose the method named agreement for the proposed ranking. The raw and gaussian rows preserve the two original readouts. All three exports were rescored independently by the original evaluator.
- Each result folder includes frame summaries, coverage tables, per-reference and per-link tables and review decisions. The method count_gap means minus the absolute difference in detection counts. The separate table for the score count contains the number of smoothed detections. In site tables an index of −1 means absent. Blank error values denote unavailable measurements. All indices start at zero.
- [Experimental edge audit](results/exploration/per_frame.csv) and [distance thresholds](results/exploration/widths.csv) describe positions after scoring. [Selection counts](results/exploration/selection.csv) compare the actual image sets retained by different rankings. Coverage changes can alter the denominator for requested links.
- [Final receipt](results/receipt.json) includes the observed runtime, test counts and bootstraps. [CSV audit](results/audit.json) records the separate implementation checks. The archived results use the first completed frozen run. Re-executing the notebook in its default mode does not repeat detector inference.

## Reproduce locally

Tested with Python 3.12.12 on Windows. The Python pins are in requirements.txt. Start in the extracted folder. Run these commands in PowerShell.

```powershell
python -I -B check_package.py
python -m venv .venv
$python = Join-Path $PWD '.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python -I -B audit.py results
```

Open the notebook with that kernel in a Jupyter frontend. The default run reads only the stored tables and four illustrative cases. For a full repeat, place the public files simulated_SSIM_test_set.pkl and experimental_test_set.pkl from [Zenodo 10887716](https://zenodo.org/records/10887716) in one local directory and set SOURCE to its Path. Use the original release only. The upstream loader verifies the two pinned sources and uses a restricted reader. The raw archives are excluded. The single synthetic pickle contains both partitions and requires several GB of RAM. Use the recorded numerical versions, allow multiple GB of disk space, and leave the working directory at the notebook root. New runs have their own directories.

For a command-line reproduction of the fixed test only, set the three thread limits and use a new output directory. Replace the first path with your local data directory.

```powershell
$source = Read-Host 'Directory containing the two original ParticleLocSeg files'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$dest = Join-Path $PWD ('repeat-' + [guid]::NewGuid())
& $python -I -B evaluate.py $source $dest
if ($LASTEXITCODE) {throw 'Inspect the receipt before continuing.'}
& $python -I -B audit.py $dest
& $python -I -B case_files.py $dest
& $python -I -B border.py $dest
```

The test outcomes have been examined. Repeating the run checks reproducibility. A later optimized method needs new data for an independent confirmation.

## Credits and timing

- Data and figure inputs from Henrik Eliasson, [Model Weights and Data](https://doi.org/10.5281/zenodo.10887716), 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Associated [paper by Eliasson and Erni](https://doi.org/10.1038/s41524-024-01360-0). Changes include the starter's grouping and coordinate conversion, image smoothing, derived coordinates, selected array copies, overlays and statistical summaries. Synthetic images are procedural. The reported distances do not establish physical strain.
- Detector, matching, source reader and scorer by the MIC Hackathon 3 local challenge contributors, [starter a7647e7](https://github.com/DL4EM/michack3-trustworthy-atoms/tree/a7647e7f460058a2b97b1b902af93f073dd290aa), [MIT terms](upstream/LICENSE).
- Codex implemented and ran the analysis, checks, figures and notebook. Claude Fable 5.2 reviewed the earlier design on prior simulations. Human scientific review is outstanding. The [announced launch](https://kaliningroup.github.io/mic_hackathon_3/agenda/) was 16:00 CET on 15 December 2026. This private evaluation finished before that start. No claim of organizer authorization or independent preregistration is made.

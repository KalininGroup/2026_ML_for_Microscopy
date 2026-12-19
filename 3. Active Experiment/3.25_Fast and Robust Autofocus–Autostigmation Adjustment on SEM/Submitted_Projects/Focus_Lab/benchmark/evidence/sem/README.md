# How much room does autofocus need?

**Study for challenge 3.25.** Open [the interactive report](Open.html) in a browser. It works offline and contains every recorded trajectory. All the examples were chosen after scoring. Extract the archive before running Python.

We compared two ways of responding to a blocked command in an offline scanning electron microscope simulator. At the narrow limit, retrying once before reversing beat remembering the limit by 211 correct stops in 2,744 starts. At the full limit the advantage fell to six. The difference of 7.47 percentage points was positive in every field. The contrast is between two complete rules. It cannot tell us whether the repeat itself helped.

Immediate reversal added 54 correct stops compared with retry under the narrow limit. At full range it added only two, with six tied fields. It failed the prespecified rule for a general recommendation. The eight fields were new to this audit. The published model trained on them. Neither the repeated starts nor the fields can stand in for independent new specimens.

## Reproduce the checks

Python 3.12.12 on Windows x64 was used for the simulation. The viewer audit also works with Python 3.14. Run commands from the extracted study directory with assertions enabled. Use a fresh destination for each derived output. The original observation hashes depend on the exact numerical libraries and the platform.

1. Run `python -I -B viewer.py --check` to verify the local manifest, the source lock, the archived movement and end states, field totals and decision counts. It only needs standard Python. The manifest covers every file except itself. The hashes help detect accidental changes. They are local records, without a third-party timestamp.
2. Run `python -I -B score.py results recomputed` to regenerate the five summary files in a new directory. Compare this with [the recorded summaries](results/summary/). One file is JSON and four are CSV.
3. To pass the images through the actor again, use the public [SEM-FASTGym V1.0 data](https://doi.org/10.5281/zenodo.25042491). The archive omits raw images. Keep the original volumes.csv and the eight folders in selection.json. Each folder needs dataset_labels.csv and 729 PNGs. The inputs.json records give the SHA-256 values used here. The data root is the directory containing volumes.csv.
4. In a separate environment with the pinned Python version, run the commands below. Set the data path for your machine. The two-worker launcher reads only the selected fields. The independent script uses the same published model and observation builder, recreates decisions from the PNGs and calculates relative movement separately. It checks every action against the new logs.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:SEM_OLD_DEPS = ''
$data = '..\..\sem_fastgym_v1'
& $py -I -B run_all.py $data rerun
& $py -I -B independent.py $data rerun replay2.json
```

Compare the two sets of episodes.csv, trajectory.csv and inputs.json using the SHA-256 values in each original receipt.json. Receipts record actual runtime and completion, so their hashes will differ. The archived replay.json records 413,980 decisions, including 392,028 requests. This run used the installed Windows runtime with the listed library versions. A new pip installation on another system has not been tested.

The archived figure was rendered in a separate environment with Matplotlib 3.11.2. To redraw, use plot.py in a working copy. viewer.py builds the HTML from viewer.template, the PNG and the logs. It checks that an existing HTML file matches. Use a separate working copy without an existing Open.html and SHA256SUMS to build a modified display.

## Reading the record

- [Protocol](Protocol.md), [selection](selection.json), [calibration](Calibration.json) and [lock](lock.json) predate scoring. The lock includes the original actor, code and metadata. The executable range is ±3 or ±4 in index units. Span is 7 or 9. The columns Z, X and Y refer to focus and two stigmation axes. Steps in DAC units are in each receipt.
- [Prior review](prior_decision.md) is a dated record of the earlier eight-field experiment. Its relative links refer to that separate review folder. Its future-tense statements describe the plan as of 14 December. The new comparison is now complete. The raw prior review messages are outside this archive.
- In episodes.csv, both means full feedback with no guard. remember skips commands that exceed a known limit. retry repeats a fully blocked request once and then backs off on a second block. reverse backs off immediately. Only an explicit stop at the reference counts as correct. A timeout can still end at the reference.
- In trajectory.csv, i is zero-based. top is the actor proposal. action is the decision after the guard. actual is the resulting offset for a movement, or the unchanged offset at termination. A terminal row whose reason is max_steps records an unexecuted proposal. The frame and observation columns store the first 16 hexadecimal characters of the SHA-256 digest. Code 0 is STOP. The [actor metadata](upstream/pretrained/plain47_64_64_32/deploy_meta.json) gives all 12 movement codes.
- [Per-field counts](results/summary/per_field.csv), [paired differences in counts](results/summary/contrasts.csv), [leave-one-date-out checks](results/summary/sensitivity.csv), [aggregate rates](results/summary/rates.csv) and [decisions](results/summary/decision.json) retain negative results. The blocked-start comparison and three examples in the viewer are exploratory.

## Origin and scope

Kevin Zhang, Magnus Ma, Luke Menezes, Yutong Liu, Yin Zhu, Masha Stanko, Zhi Yi Wang, Dian Yu, Jane Howe and Jason Hattrick-Simpers (2026), [SEM-FASTGym](https://doi.org/10.5281/zenodo.25042491), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data supplied the metadata and the images from which the paths and statistics were derived. Selected [upstream files](https://github.com/zzy-kevin/SEM-FASTGym/tree/95d5048c8623050ba747a8a16940952c23c87350) and the published plain47 model are included with the [MIT license](upstream/LICENSE).

All runs used offline recordings. No instrument was connected.

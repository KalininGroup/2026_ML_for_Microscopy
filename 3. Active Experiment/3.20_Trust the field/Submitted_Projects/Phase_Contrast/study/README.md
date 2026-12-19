# Run the holography replay

[Quick checks](START-HERE.md) · [Executed notebook](Replay.ipynb) · [Input formats](INPUTS.md) · [Methods](SOFTWARE.md) · [Evidence](science/README.md)

Use this software to compare acquisition decisions on simulated counts or inspect a reference convention on recorded intensities. It runs offline after installation. It cannot operate a microscope. The recording inspector withholds quantitative interpretation, and the spatial diagnostic approves no tiles.

## Set up a local environment

The [standard-library checks](START-HERE.md) need no packages. For numerical work, enter `study/` once from the repository root. Run the remaining commands on this page in that directory, in the same shell.

```sh
cd study
WORK="$(mktemp -d)"
python3.12 -m venv "${WORK:?}/env"
. "${WORK:?}/env/bin/activate"
python -m pip install -r requirements-notebook-312.txt
python -m pip check
```

The commands above install the full Python 3.12 environment. For a smaller command-line installation, substitute `requirements.txt` and skip the notebook command. Installation uses a package index unless you add `--no-index --find-links "$WHEELS"` with a compatible local wheel collection.

| Workflow | Dependency file | Tested Python |
|---|---|---|
| Numerical tests, examples, reference checks and scoring | [NumPy, SciPy and Pillow](requirements.txt) | 3.12.12 |
| All of the above plus notebook execution | [Python 3.12 pins](requirements-notebook-312.txt) | 3.12.12 |
| Original notebook environment, in a separate Python 3.14 environment | [Python 3.14 pins](requirements-notebook.txt) | 3.14.0 |

## Follow one decision

```sh
python -IB run.py test
python -IB run.py demo
```

The demo prints five deterministic examples without shot noise. Numbers count both frame types. Compact reports after 32 frames in `bright` (`R32`). In `steady` and `recovery` it declines after eight frames (`W8`). The two histories match through eight **pairs**. Waiting sees a later improvement in `recovery` and reports at 32 frames. A controller that declined never saw that improvement. Identical toy frames can also give a zero-width Student interval.

With the full notebook environment, reproduce the [saved replay](Replay.ipynb) in a new file.

```sh
python -IB run.py notebook --output "${WORK:?}/replay.ipynb"
```

The runner uses a fresh local kernel over POSIX IPC. Expect 13 executed cells, five figures and seven tables. The [tested environments](VERIFICATION.md) ran on macOS. To work interactively, start the kernel inside `study/`. The linked source files live beside the archived notebook in this directory. A notebook written to a temporary folder keeps its outputs but its relative links still assume that layout. Use new output names on repeat runs. No original training or assessment histories are regenerated.

## Trace a refusal and compare alternatives

```sh
python -IB run.py examples "${WORK:?}/teaching"
TEACHING="$WORK/teaching"
python -IB run.py trace "$TEACHING/counts/recovery.npy" --simulation --method compact
python -IB run.py compare "$TEACHING/counts/recovery.npy" --simulation --truth "$TEACHING/truth/recovery.npy" --methods compact wait pooled16
python -IB run.py score "$TEACHING/index.csv" --simulation --methods pooled16 weighted16 wait compact projection48
```

`examples` writes six teaching stacks, including a separate motion example. `trace` exposes only the observed history up to the stop. A refusal has no estimate or interval. `compare` scores each method after its decision. The batch command holds target phases back until every method has stopped. Do not add the separate methods' costs together.

For a full-stack illustration and a check of the recording interface using toy data, continue in the same shell.

```sh
python -IB run.py motion "$TEACHING/counts/moving.npy" --simulation --ramp-bound-mrad 0 --truth "$TEACHING/truth/moving.npy" --output "$WORK/maps.npz"
python -IB run.py reference "$TEACHING/object.npy" "$TEACHING/reference.npy" --carrier 0 28 --radius 8
```

The zero ramp bound and carrier in these commands are known properties of the drawings. For your own [simulated histories or recorded intensities](INPUTS.md), supply independently supported values. Never set `--simulation` on a recording. The optional [38-pair reference diagnostic](ATTRIBUTION.md#preparing-the-external-vacuum-diagnostic) needs the original images and matching manifest, which are excluded here.

## Reconcile the evidence

```sh
python -IBS ../check_acquisition.py
python -IBS science/forecast/check.py
python -IBS science/verify.py
python -IBS evidence/recovery/check.py --setting demo
```

- The [scheduled forecasts](science/FORECASTS.md) share a training pool. Their refusal cutoffs came from another 28,800 simulated histories. The offline audit checks the saved thresholds and exact upper bounds. The [13-method extract](science/eight-conditions.csv) separates all-attempt errors from errors among issued reports.
- The [eight-condition replay](science/ACQUISITION.md) grades regional contrast errors above 30 mrad. The [exact default and six demonstration settings](evidence/recovery/README.md) use different noisy simulations. After an interruption, the team retained 108 completed grading batches and graded the 312 missing batches. Forecasts and timings were locked beforehand. The retained batches were hashed as a set afterward.
- [Whole-map reconstruction](science/RECONSTRUCTION.md) always costs 32 frames. The 780 versus 566 changing-field comparison is secondary. The original stationary protection test and later switching remedy failed. An earlier interruption during training preprocessing left the first 400 processing times unavailable. All 1,920 training histories and those first 400 processed records were retained.
- In the [display test](science/REPORTING.md), all 24 procedures failed calibration and withheld every one of 1,920 test displays. Conditional error is undefined. The [recorded reference check](science/REFERENCE.md) identifies sensitivity to a processing choice. It supplies no physical sign or independent phase truth.

[Statistical limits](STATISTICS.md) · [Prior work](PRIOR-WORK.md) · [Software checks](VERIFICATION.md) · [Authors and assistance](../CONTRIBUTIONS.md) · [Sources](ATTRIBUTION.md) · [Starter MIT notice](STARTER-LICENSE.txt)

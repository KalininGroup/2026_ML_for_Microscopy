# Software verification · Trustworthy holography

## Checks on the acquisition comparison

Run these commands in the repository root with the Python standard library.

```sh
python3.12 -IBS check_acquisition.py
python3.12 -IBS study/science/forecast/check.py
```

The [acquisition check](../check_acquisition.py) reconciles the per-look and per-arm costs, the matched estimator stops, all 13 rows of the [eight-condition extract](science/eight-conditions.csv), default-setting budgets and the separate starter adjustment. It recalculates point estimates and reads archived bootstrap endpoints. The [forecast check](science/forecast/check.py) verifies numerical file identities, recomputes ranks and compares the selected thresholds with both deployed fits. It checks 576 stored one-sided binomial limits by substitution, two for each of 36 options in eight conditions, then checks which information threshold passed. See [forecast provenance and limits](science/FORECASTS.md).

The revised [notebook](Replay.ipynb) clarifies what changed at identical stops. The section 4 comparison cell was executed separately against its frozen CSVs with the standard-library table formatter and captured output. Its HTML table was unchanged. The other twelve code cells and their cached outputs were preserved. The complete earlier kernel run below describes the original notebook with SHA-256 `43c9f1f5a1b77243ee056757d34812f12717433d824b08b035ea6ff89d785b34`. The individual history records and original bootstrap draws are outside this package.

## Earlier independent software verification

A fresh project copy on Apple silicon macOS 26.7.3 used CPython 3.12.12 with NumPy 2.3.5, SciPy 1.17.0 and Pillow 13.0.0. The installer used only local wheel contents. The verifier checked every installed version, rejected inherited site packages and Python paths, and limited numerical libraries to one thread.

From the directory corresponding to `study/`, the detached run exercised these commands on deterministic fringes. The example directory and output file must be new.

```sh
python -IB run.py test
python -IB run.py demo
python -IB run.py examples check-input
python -IB run.py compare check-input/counts/default.npy --simulation
python -IB run.py motion check-input/counts/moving.npy --simulation --ramp-bound-mrad 10 --output check-motion.npz
python -IB run.py reference check-input/object.npy check-input/reference.npy --carrier 0 28 --radius 8
```

- All 16 regression tests passed. These include checks on paid observations, refusal denominators, late recovery, malformed inputs, model digests and identical-count ambiguity.
- The default synthetic example returned 26 scalar alternatives. The starter issued after four pairs, waiting withheld after 16 pairs, and the projection rule issued after 16 pairs. Pairs count one object and one reference frame. The repeated noiseless fringes can give zero empirical variability in this example.
- The separate README walkthrough passed on all six freshly generated teaching stacks, including the five-method batch command, object and reference cost accounting, and motion diagnostics with the teaching target. This comparison uses invented arrays and has no benchmark interpretation.
- The motion file contained five finite estimates. Independent numerical differences reproduced all five gradient arrays, and tile ranks covered 1 through 49 once each. The diagnostic authorized zero tiles. The 10 mrad bound was an explicit example input.
- The reference check withheld its quantitative result and returned no contrast or interval. This example used synthetic object and reference arrays.
- `Replay.ipynb` ran separately in a new environment using all 47 pins in `requirements-notebook-312.txt`. A local IPC kernel executed 13 code cells after clearing the 23 cached outputs in memory. All seven HTML tables, 11 text streams and five PNGs matched the original outputs byte for byte.
- The supplied `python -IB run.py notebook --output ../rechecked.ipynb` also completed. It refused an occupied filename and a separate three-package environment without a kernel, with exit code 2 and no overwritten output.
- `python -IB science/rebuild.py --output rebuilt-figures` produced six PNG and SVG pairs and eight plotting tables. All 20 files matched byte for byte. The standard-library arithmetic and reference checks and the dedicated `--check` rebuild passed.

These are software checks. They cannot establish accuracy or uncertainty calibration on real records. The software checks used no experimental stack, original assessment records or instrument session. The independent run did not repeat the scientific comparisons, and it did not test the separate recorded-data archive loader or another operating system.

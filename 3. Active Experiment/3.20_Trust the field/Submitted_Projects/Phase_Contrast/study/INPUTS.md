# Inputs, outputs and refusals

Follow the [installation guide](README.md), then run the commands in this guide from `study/` with the same Python environment activated. `run.py` is the only interface needed. Keep numerical data local. Use only files you trust and are authorized to analyze. Never run a recorded intensity stack through a command marked `--simulation`.

| Input available | Command | What you receive |
|---|---|---|
| None | `demo` | Five deterministic scalar examples with decisions and two-arm frame counts |
| None | `examples teaching` | Six toy stacks including a changing specimen, targets, an index and a pair of recording-format arrays |
| A simulated count history | `trace` | One rule's decisions and paid information history, without target access |
| One simulation, optionally with its known phase | `compare` | Per-method scalar decisions and optional errors for that scene |
| Independent simulations with known phases | `score` | Per-method aggregate results over a CSV index |
| A compatible moving simulation | `motion` | Diagnostic phase, gradient and tile-rank arrays, with all tiles withheld |
| Object and reference intensities | `reference` | Common-origin, strength, duplicate-frame and repeatability checks |
| Exact organizer-prepared vacuum collection | `public` | Reference pixel sensitivity for the 38 matched pairs |

## Simulation files

Use single C-order NumPy v1 or v2 arrays. Paths must refer to regular files. Use direct relative paths or absolute paths, without a linked filename or `..` components. The numerical loaders disable pickle. Do not append a second array or padding. The CLI writes fresh outputs and refuses to overwrite an existing example directory, notebook or map file.

* **Counts** have shape (16, 2, 128, 128). Index frames chronologically with object first and matched empty reference second in each pair. Supply nonnegative integer-valued detector counts below 2⁵³ and positive channel means. Integer-valued float32 arrays from the starter are valid. Do not normalize, resize, clip or convert a reconstructed phase image into counts.
* **Phase target**, when used, is a separate finite real (128, 128) array in radians, on the same grid, at the initial exposure. Keep it out of decisions. A fitted phase map from a recording is not ground truth.
* **Optics** use a signed positive carrier at row 0, column 28, in FFT bins. The circular aperture is flat through radius 4 and tapers to zero at 8. A single phase mean is removed. The scalar is the right-minus-left mean over rows [42,85) and columns [80,112) minus [16,48) in zero-based indexing. Derivatives are row then column in radians per pixel. Confirm channel order, sign, registration, valid branch and a compatible acquisition before declaring a simulation.
* **The moving-field model** additionally requires varying spatial intensities in each frame and counts below 65,535. The two learned responses are conditional on the stated simulated motion families. A novel specimen or a different camera can violate those assumptions. Information and visible fringes cannot independently establish a residual reference bound.

For existing organizer arrays `objects`, `references` and `phase`, save one example below. Reserve a new directory and independent scene identities. No bundled generator is called by this example.

```python
from pathlib import Path
import numpy as np

root = Path("my-scenes")
root.mkdir()
(root / "counts").mkdir()
(root / "truth").mkdir()
(root / "index.csv").write_text("scene_id\nexample_a\n", encoding="utf-8")
x = np.stack((objects, references), axis=1)
np.save(root / "counts/example_a.npy", np.ascontiguousarray(x), allow_pickle=False)
np.save(root / "truth/example_a.npy", np.ascontiguousarray(phase), allow_pickle=False)
```

## Scalar replay and grading

```bash
python -IB run.py methods
python -IB run.py trace my-scenes/counts/example_a.npy --simulation --method wait
python -IB run.py compare my-scenes/counts/example_a.npy --simulation --truth my-scenes/truth/example_a.npy --methods pooled4 pooled8 pooled16 starter weighted16 wait compact projection48
python -IB run.py score my-scenes/index.csv --simulation
```

`trace` advances one method only as far as its terminal look. The file layout is validated first. No later count is supplied to that controller. It returns JSON including per-pair information, matched frame counts, cumulative observed counts per pixel for each arm, the stop reason and the simulated decision. A refusal exposes no contrast or interval. `wait` is the explicit 64-threshold reference if you omit the method. It can refuse every default field.

`compare` and `score` default to all 25 scalar-study rules plus the separately matched starter. Use `--methods` to select a nonempty, nonrepeating subset. Each method sees the same initial sequence but receives a fresh iterator. A full input bank is needed to compare every possible stop. Treat the methods as alternative runs. Never add their costs together as the cost of one deployment.

The index must contain exactly one column headed `scene_id`, with 1–80 letters, digits, underscores or hyphens per identifier. Put matching files under `counts/` and `truth/` beside the index. Identifiers must be unique ignoring case. Numerically identical count histories under different IDs are rejected. Related crops, variants and repeats can still be dependent. Keep the same parent out of training and calibration.

`score` saves each unique terminal map in private temporary storage with an integrity digest, then opens the target phases only after all decisions are fixed. Temporary records disappear after grading. Allow scratch space proportional to the number of scenes and distinct terminal maps. The JSON contains aggregates. For a per-scene check use `compare --truth`.

* `wrong` means issued absolute contrast error above 30 mrad. `vulnerable` means above 20 mrad, leaving room for a hypothetical additional 10 mrad discrepancy. Those limits are conditional and cannot identify an instrument bias. There is no vulnerability label without simulation truth.
* Conditional errors, band coverage and widths use issued estimates. JSON `null` means the denominator is empty. The per-attempt columns include refusals in their denominator. The one-sided 95% exact upper limits require independent comparable parents. They do not correct for post hoc selection or certify an unfamiliar population.
* Arithmetic and starter widths use a three-look Student calculation. Pooled and weighted methods use the full width of a fixed ±30 mrad band. All-attempt phase and gradient RMSE assess terminal reconstructions on the 112² interior, even for refused scalar attempts. These diagnostic errors confer no reporting authority.

## Initial-state maps for simulations

```bash
python -IB run.py examples local-scenes
python -IB run.py motion local-scenes/counts/moving.npy --simulation --ramp-bound-mrad 0 --truth local-scenes/truth/moving.npy --output local-scenes/maps.npz
```

The example declares zero unknown horizontal ramp for a **constructed** signal. In any other simulation, supply the independently known coefficient limit in [0,10] mrad. At column x, the corresponding absolute phase allowance is the coefficient times |x−63.5|/64. This argument confirms compatibility only. Optional truth grading always reserves the full 10 mrad study bound and its 10/64 mrad-per-pixel horizontal derivative. It never retunes the rankings.

```python
import json
import numpy as np

with np.load("local-scenes/maps.npz", allow_pickle=False) as result:
    print(json.loads(str(result["summary"])))
    phase = result["adaptive"][8:120, 8:120]
    dy, dx = result["adaptive_gradient_yx"][:, 8:120, 8:120]
    rank = result["rank"]                 # 7 by 7, 1 is the lowest predicted risk
    authorized = result["approved_tiles"] # always false
```

The five full 128² phase keys are `weighted`, `physical3`, `linear`, `adaptive` and `switched`. Each has its own `_gradient_yx` array calculated before cropping. With `--truth`, each `_truth_error` gives the largest normalized error within each of 49 tiles. Values above one fail the simultaneous criterion. `log_error_score` is the predictor output on the adaptive estimate. Its ranking is an illustration, never a probability or permission to use a tile. The 48 and 96 indicators describe eligibility only. The command always charges 16 pairs even if a scalar replay ended sooner.

## Recorded intensities

```bash
python -IB run.py reference local-scenes/object.npy local-scenes/reference.npy --carrier 0 28 --radius 8
```

Replace these illustrative values with the measured, signed carrier coordinates (row then column) and aperture radius in FFT bins. Supply one real image (rows, columns) or a chronological stack (frames, rows, columns) per arm. Finite real values, positive means and matching grids are required. Files may contain different numbers of frames. Frame identity and repeated acquisitions are not inferred from filenames.

The analysis grid defaults to the native size. For native dimensions over 2,048, supply `--shape ROWS COLUMNS` with dimensions between 32 and 2,048 and no larger than the input. The native limit is 8,192 per side and 2 GiB per file. The common carrier must keep the passband clear of DC, conjugate overlap and Nyquist limits. Radius must be at least 2 and below half the smaller analysis dimension. Use `--search` in [0, radius). Its default is 3, so a radius of 2 or 3 needs a smaller search value.

Optional `--shifts shifts.npy` supplies independent **correction** translations (row, column) per object frame in analysis-grid pixels. The Fourier shift is circular. Review the valid support before using it. With no file the software does not estimate alignment. A typical historical grid specification was `--carrier 199 141 --radius 64 --shape 479 463 --search 7`. It is not a universal preset.

Review warnings about clipping, weak fringes, competing peaks, branch residues, duplicate frames or differing peak coordinates. When each arm has at least two frames, the first and last equal-length halves also give repeatability diagnostics. An odd middle frame contributes to the pooled check only. Split differences may reveal cancellation. The physical contrast is withheld even if a test is quiet. Do not interpret a phase derivative as a magnetic field without independent calibration, geometry and separation of electrostatic contributions.

## The 38 Luo vacuum pairs

```bash
python -IB run.py public /absolute/path/to/prepared-public new-vacuum-check
```

This optional reader expects the organizer-prepared `manifest.json` and `Extracted/` directory, preserving original TIFF files, detector groups and the exact SHA-256 inventory. See [archive provenance and access limitations](ATTRIBUTION.md#preparing-the-external-vacuum-diagnostic). The checked roster uses 38 pairs and excludes two unpaired references. No file is downloaded. Use a new output directory. Reject partial results if validation fails.

The output holds 33 coordinate assignments per pair in `offsets.csv`, four sensitivity ranges per pair in `pairs.csv`, grouped statistics in `summary.csv` and a withholding decision in `interpretation.json`. A pixel offset here changes spatial correspondence. Moving a Fourier origin by a bin is a separate operation. These 76 recorded exposures cost no new acquisition and provide no known phase target.

## Exit status

Successful simulation reports, valid refusals and completed diagnostics return zero. Invalid arguments, inaccessible or malformed data and failed consistency checks return 2. The regression command returns 1 if a test fails. Treat every nonzero exit as an invalid result. Keep output locations new and verify the [operator limits](science/README.md) before interpreting any example.

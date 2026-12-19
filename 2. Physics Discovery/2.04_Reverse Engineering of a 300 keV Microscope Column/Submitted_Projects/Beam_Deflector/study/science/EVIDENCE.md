# Evidence and reproduction

These are aggregate results from numerical experiments with a public simulator. The figures are original plots of those aggregates, except for a labeled analytic sketch. No instrument identifiers, per-case labels, camera images or individual forecasts are distributed here. The [package attribution](../ATTRIBUTION.md) covers software origins and contributions. A local checksum check carries no publication permission.

## Rebuild from an extracted copy

Run from the `science` folder. The two numerical checks require only Python's standard library and preserve all inputs by default.

```bash
python3 -IBS verify.py
python3 -IBS check63.py
```

For optional exports, run the following commands in the same shell from the extracted package’s `science` folder. The first command creates a temporary parent **outside** the package. Each tool creates a separate new subdirectory. Existing destinations are refused, including existing empty folders. Rerun the first command for another fresh set.

```bash
output_root="$(mktemp -d)"
python3 -IBS verify.py --write-derived "${output_root:?}/historical"
python3 -IBS check63.py --write-derived "${output_root:?}/confirmation"
```

The checks validate the existing tables against the source records before exporting freshly derived copies. Omitting `--write-derived` keeps both commands read-only.

The plotting environment used Python 3.12.12 and Matplotlib 3.10.8. The [plot-only requirements](requirements-plots.txt) are independent of the solver and notebook. In a Python environment with those versions already installed, run

```bash
python3 -IB rebuild.py --output "${output_root:?}/figures"
```

This writes every figure in PNG and SVG without an interactive window. The `--output` argument is required and its destination must be new. Add `--only paired63` for just the primary comparison. The script makes no requests for external data. Vector text is stored as paths for portability. Byte-for-byte rendering can depend on the font and graphics libraries.

| Figure | Numerical source | Outputs |
|---|---|---|
| Eight-method axial error and score | [63-column effects](data/effects63.csv) | [PNG](figures/paired63.png) · [SVG](figures/paired63.svg) |
| Property versus instrument coverage | [Rates and denominators](data/reliability63.csv) and [paired changes](data/effects63.csv) | [PNG](figures/reliability63.png) · [SVG](figures/reliability63.svg) |
| Two possible optical paths | [Invented normalized lengths and slopes](data/schematic.csv) and drawing geometry in [the script](rebuild.py) | [PNG](figures/optical_path.png) · [SVG](figures/optical_path.svg) |
| Historical matched score differences | [Contrasts](data/contrasts.csv) | [PNG](figures/score_comparison.png) · [SVG](figures/score_comparison.svg) |
| Historical gun deflector errors | [Means](data/comparisons.csv), [contrasts](data/contrasts.csv) and [reported failure counts](data/reported.csv) | [PNG](figures/height.png) · [SVG](figures/height.svg) |
| Historical simultaneous coverage | [Interval summaries](data/precision.csv) | [PNG](figures/precision.png) · [SVG](figures/precision.svg) |

## Where each number comes from

**63-column comparison.** [check63.py](check63.py) verifies the [nine-file aggregate receipt](data/assessment.sha256) against the [portable assessment](../evidence/recovery/assessment/summary.csv). It reconciles the 416 property rows with the eight whole-method means, including the 60/40 weighting, all 49 unchanged property means, class frequencies, marginal and simultaneous counts, and the arithmetic of adverse events. It checks the 56 paired comparisons, directions, gate conditions, acquisition arithmetic and triple totals. The trial's [independent verification path](../evidence/recovery/README.md) and [reference-class check](../evidence/identifiability/README.md) are separate.

In [effects63.csv](data/effects63.csv), a positive gain means higher score or smaller absolute axial error with the full correction. The last three score contributions divide each difference of component means by 52. The full row is the reference and has no paired uncertainty interval. [reliability63.csv](data/reliability63.csv) preserves the numerator and denominator for every rate. A declaration, a property, and a whole microscope are different counting units.

**Earlier panels.** The [source ledger](data/sources.csv) names each of 16 aggregate files from the private 16 December presentation freeze and records its original SHA-256. Only the files in the `local_file` column are needed here. The second column preserves the relative provenance inside that older freeze. The [historical audit](verify.py) recreates 28 summaries and 28 paired metric contrasts. It directly checks the binomial tail probabilities behind all 72 interval rows, matches coordinate means and widths, and verifies the accounting for the rotation and schedule studies.

- [comparisons.csv](data/comparisons.csv) contains the first 32, the 16 support checks and the 40 joint-interval study. The roster labels are `first32`, `support16` and `joint40`. The earlier `learned` method corresponds to the full correction, `distance` to the displacement regression and `learned_no_current` to removal of the extra gun-current term. `complete` is the number of reports with all 52 properties inside their ±2 SD intervals. For masked support checks that count is out of 96 replays of 16 instruments, with each six-mask group analyzed together. `failed` is a reported fit-failure count. A blank denotes no count imported, never zero.
- [contrasts.csv](data/contrasts.csv) preserves the direction of improvement. `height_mae_mm` is the control error minus the full error. `score` is the full score minus the control score. The masked paired win counts have 16 independent units. The blank historical 40-column position loss count was not inferred from the published wins.
- [precision.csv](data/precision.csv) is the original 40-column coverage summary. `local,raw2` denotes reported marginal bands. `r36` and `r39` are separate order statistics from the 39-column calibration. `mean` is the arithmetic mean half-width in prior SDs, `geo` the geometric mean full width. `hits` counts complete coverage within the named family. The [property table](data/source/joint40_properties.csv) uses rank 36 and reports errors in prior units. Multiply gun-position errors by 2 mm for native units.
- [reported.csv](data/reported.csv) is a **manual aggregate transcription**. The first-panel protocol and results supplied the overlap sensitivity and current-branch counts. The 39/40 study summary supplied fallbacks, score ties, severe errors and support counts. The earlier count audit and the [separate class review](../evidence/identifiability/README.md) support the class totals and post hoc severe-error split. These inputs are digest-locked. Arithmetic can check their consequences, but cannot independently recover them from the other exported means.

## What has and has not been verified

A passing numerical check establishes aggregate consistency and agreement with the recorded files. It does not independently recompute paired resampling endpoints, re-create individual assignments, establish calibration under population shift or verify performance on secret instruments. The [post hoc common-width calculation](UNCERTAINTY.md) is conditional on the recorded count constraints. The [historical auxiliary tests](HISTORY.md) are separately costed simulations. The optical-path sketch is illustrative. No image in this section is a measured micrograph.

## Check the output protections

[The regression test](test_outputs.py) runs each exporter in an automatically removed temporary directory. It verifies read-only defaults for both table checks, requires a destination for the renderer and checks refusal of already existing empty and populated output directories. It also compares the four derived tables byte for byte, inspects all 12 graphics and confirms that none of the packaged assets changed.

```bash
python3 -IB test_outputs.py --tables-only
python3 -IB test_outputs.py
```

The second command needs the plotting environment. For a byte-for-byte figure comparison on the original library versions, use `python3 -IB test_outputs.py --exact`. The [verification record](verification.txt) reports the clean-copy result and its limits.

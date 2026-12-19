# One sparse input with known answers

**This deterministic drawing tests the physical readers.** It contains 97 deliberately dimmed lattice sites. Neither the drawing nor its labels came from EMSeek. The archived neural-network comparison covers different inputs, algorithms and timings. [See the distinction](../CNN-METHOD.md).

## Inspect the example without installing packages

Run from the repository root with Python’s standard library.

```sh
python3 -IBS study/example/verify.py
```

The [checker](verify.py) reads the [expected physical predictions](expected.json), verifies the three file digests and matches coordinates to the [97 planted targets](targets.csv). On this particular drawing each call has at most one target within 3 px and each target has at most one such call. The checker rejects ambiguous cases. The [general evaluator](../core/readers/compare.py) instead solves the full assignment problem.

| Direct rank | Predicted center (x, y) | Distance to nearest target | Decision |
|---:|---:|---:|---|
| 1 | (296.081, 425.631) | 0.146 px | Matched |
| 98 | (55.253, 552.908) | 42.251 px | False call |

The direct path issued 99 candidates, including two false calls. The completion path issued 98 with one false call. Both matched every planted target. This example checks the software on one known input. It cannot estimate detection accuracy on a new specimen.

## Run the detector and compare

Use the [Python 3.12 environment](../START-HERE.md) with NumPy, SciPy and Pillow. Run from the repository root with a fresh output filename.

```sh
python3.12 -IB study/run.py packet --field-id 1 --fraction 20 --arm both \
  --input study/example/packet.csv --out my-sites.json
python3.12 -IBS study/example/verify.py my-sites.json
```

The first command sees only the [measured packet](packet.csv), field identifier and sampling fraction. It does not read targets. The second checks the same support and observed-value hashes, output status, list sizes, gates, ranking, coordinates and scores. Numerical comparisons allow an absolute difference of 0.00001 for positions and scores. Floating-point or ranking differences elsewhere should be investigated before drawing conclusions.

## Input and coordinate convention

The [drawing generator](../core/readers/illustration.py) uses seed 950062105. The [sampling code](../core/readers/benchmark.py) selects the native 20% mask for field 1 without extra read noise. The CSV contains the 209,715 observed positions of a 1,024 × 1,024 drawing in increasing row and column order. Its `x,y` columns are integer pixel indices. Unobserved positions have no CSV row.

The expected JSON comes from the reference physical implementation with the bundled Continuous rule. The gates are 32 for direct detection and 64 after completion. Coordinates in `targets.csv` and in each JSON `sites` list are continuous pixel centers measured from the upper-left image boundary. Pixel (0, 0) has center (0.5, 0.5). Scores rank deficits in intensity. They are not probabilities or chemical identities.

The project generated all three example files. [Code and source credits](../ATTRIBUTION.md) · [Input requirements and refusal behavior](../INPUTS.md)

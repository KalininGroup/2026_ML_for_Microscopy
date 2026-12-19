# Bring your own development summaries

The [training demo](train_demo.py) accepts two distinct files. Keep test labels out of both. Choose a fresh destination for the two example files. The program itself only prints to standard output.

```bash
python3 -IB learning/train_demo.py --example-development > example-development.csv
python3 -IB learning/train_demo.py --example-query > example-query.csv
python3 -IB learning/train_demo.py --development example-development.csv --query example-query.csv
```

Omit `--query` to see the validation and coefficients alone. The two generated files are synthetic and safe to inspect. The JSON is diagnostic output. It cannot replace the production model file.

## Exact schema

Use UTF-8 comma-separated text, one record per view, with all four views present for every instrument group. The training table requires this exact header and order.

```text
group,view,cx_mm,cy_mm,rms_mm,pixels,detected,expected,split,model_x_mm,model_y_mm
```

A new unlabelled query uses the shorter header below. The parser rejects extra columns.

```text
group,view,cx_mm,cy_mm,rms_mm,pixels,detected,expected
```

| Field | Meaning |
|---|---|
| group | One stable instrument pseudonym. Start with a letter and use up to 64 letters, digits, underscores or hyphens. |
| view | 1, 2, 3 or 4. The ordered C1, C2, deflection controls are (0.85,1,3), (1,1,3), (1,1.88,3) and (1.16,1,3). |
| cx_mm, cy_mm | Measured spot center relative to detector origin in mm. Positive x right, positive y up. |
| rms_mm | Nonnegative radial RMS spot size about that center, in mm. Do not substitute the diameter. |
| pixels | Number of occupied pixels in the 1024 × 1024 binned frame. |
| detected, expected | Measured integrated count and positive expected count in electrons. |
| split | Exactly train or validation. All views of the same instrument belong to the same partition. |
| model_x_mm, model_y_mm | Predicted center from a physical forward model using the known development gun parameters and the inferred source, rotated into the detector frame. Available only for supervised development. |

## Guardrails

The historical quality rule requires nonempty pixels, detected/expected strictly above 0.985 and max(|cx|,|cy|) + 2 × RMS radius strictly below 28.672 mm. Training projects the discrepancy only for accepted views. The physical inversion additionally requires displacement strictly above .03 mm. In particular, a small valid training displacement and an eligible inversion displacement are different conditions. A zero training displacement has no radial direction and triggers an input error.

Keep a rejected view in the CSV and leave its two training target fields blank. For an empty view use zero occupied pixels, zero detected count, positive expected count and blank center and radius. A rejected or below-threshold query returns `usable_by_inversion` false and no correction. This demo additionally requires at least three supported training groups and a full-rank three-column design in every view. These teaching safeguards avoid interpreting an unobservable feature effect as a supported coefficient.

Reserve entire instrument groups for validation before training. Keep variants, repeat scans and related exports with their parent group. The script rejects duplicate views, renamed casing, overlapping query groups, inconsistent partitions, malformed numbers and missing records. It cannot detect two names for one instrument or validate the upstream optical model. Do not re-use the held-out validation answer to select a model and then report it as independent evidence.

## Interpret the JSON

The `coefficients` field contains per-view rows in settings order. The constant, distance and local models have one, two and three coefficients, respectively. The intercept and normalized-distance slope are expressed in mm, while the radius slope multiplies a value already in mm. The validation metric averages absolute radial mismatch in µm over good views inside each group, then gives each supported group equal weight. A group with no supported validation view is counted separately and excluded from the conditional mean. If none are supported, the script refuses to report an error.

For an eligible query the output gives the proposed correction in mm for each control. In the physical inversion it is subtracted from the modeled-minus-measured radial residual. It is neither a height estimate nor an authorization to adjust an instrument. The [main input guide](../INPUTS.md) covers running the separate all-property calculation.

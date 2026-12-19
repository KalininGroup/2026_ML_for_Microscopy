# AFM Contact

By **William W. Hyatt II**

AFM Contact locates a single contact event on each atomic force microscopy retraction curve. It reports the sample, force and displacement, reconstructs the state sequence, and flags ambiguous curves for human review.

**The adaptive ensemble matched 80.63% of human annotations within five samples.** The optional [strict review policy](#route-ambiguous-curves-to-a-person) separated 1,403 curves eligible for automation from 995 requiring review. The review queue captured 174 of 184 major errors in the seven-grid study.

## See an ambiguous curve

Download or extract the repository and open [examples/review.html](examples/review.html) in a browser. No installation is needed. Select **Flagged only**, choose **Curve 5**, then select **Contact window**. You can [correct a contact and export all six curves](#correct-contacts-and-export-the-final-csv) in this offline demo.

![Curve 5 in the offline editor. The adaptive prediction is 148. An example correction to sample 144 is shown in pink before saving.](docs/review.png)

The ensemble makes two separate decisions.

1. **Which contact should it report?** Start with XGBoost. When its candidate range is wider than 10 samples and the neural models agree closely, use the midpoint of the compact CNN and pretrained U-Net picks. On curve 5 the range is 45 samples wide and the midpoint of 146 and 150 is **148**. The [model card](docs/MODEL_CARD.md) gives the exact agreement checks.
2. **Should a person inspect the curve?** The standard policy flags a gap above 10 samples between XGBoost and the pretrained U-Net. The demo uses the strict policy, which also flags an XGBoost candidate range wider than 10 samples. Curve 5 triggers both checks.

| Synthetic curve | XGBoost | Compact CNN | U-Net | Adaptive pick | Gap | Width | Strict decision |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 138 | 138 | 138 | 138 | 0 | 8 | Automatic |
| 2 | 135 | 133 | 133 | 133 | 2 | 14 | Review for width |
| 3 | 91 | 91 | 91 | 91 | 0 | 3 | Automatic |
| 4 | 173 | 179 | 182 | 181 | 9 | 19 | Review for width |
| 5 | 125 | 146 | 150 | **148** | 25 | 45 | Review for both |
| 6 | 139 | 178 | 180 | **139** | 41 | 9 | Review for gap |

Curve 4 shows why the width check matters. The picks differ by just nine samples, but XGBoost's range spans 19. Only strict mode sends this curve to review. On curve 6 the range is narrow, yet the 41-sample disagreement triggers review under either policy. These examples use synthetic signals. The accuracy results below come from experimental data.

## How well did it work on unseen curves?

We grouped **2,398 distinct curves with 3,800 human annotations** by their seven displacement grids. In each round, we trained on six groups and tested on the seventh. We kept that test group out of both pretraining and supervised training, and kept duplicate curves together. After seven rounds, each curve had one prediction from a model that had never trained on it. These are the **held-out results**.

![Accuracy, mean error and large error counts across the held-out grids](benchmarks/performance.png)

The adaptive ensemble improved agreement within five samples from **79.24% to 80.63%**, matching 53 more human marks than XGBoost. It corrected 18 major errors and introduced 14, reducing the total from 188 to 184. Errors over 50 samples rose from 8 to 19, so **XGBoost remains the default**. Its mean absolute error was 28.3% lower than picking the minimum force.

Agreement within five samples counts each human mark separately. A **major error** counts a curve once if the prediction is more than 10 samples from **every** human mark on it. The same rule applies at 50 samples.

## Decide how much to automate

The standard `review` flag sent **110 curves (4.59%)** to the review queue. Among them, 41 had a major adaptive error (37.27%). Among the other 2,288 curves, 143 had a major error (6.25%). The queue concentrated errors, but it caught only **41 of 184**. Agreement between models can hide a shared mistake.

On the 16 difficult curves selected from prior XGBoost failures, the ensemble corrected five and the flag identified ten for review. These cases illustrate how the workflow handles known failures. Their selection favors alternatives to XGBoost.

Choose a review policy based on the cost of a missed contact and the time available for inspection. Each row below applies a different filter to the **same adaptive predictions**. The last two columns measure agreement with human marks and major errors among the curves eligible for automation.

| Review rule | To inspect | Major errors caught | Eligible for automation | Within ±5 | Major errors left |
|---|---:|---:|---:|---:|---:|
| Standard | 110 (4.59%) | 41 / 184 | 2,288 (95.41%) | 82.70% | 143 (6.25%) |
| Broader | 159 (6.63%) | 50 / 184 | 2,239 (93.37%) | 83.63% | 134 (5.98%) |
| **Strict** | **995 (41.49%)** | **174 / 184** | **1,403 (58.51%)** | **91.70%** | **10 (0.71%)** |

The broader `ensemble_review` flag checks both the range across the three model picks and the range across the compact CNN and the three U-Net runs. Either range above ten triggers review.

The strict policy sends a curve for inspection if either `gap_samples` or `xgb_width` exceeds ten samples. The width measures the distance between candidate positions decoded from XGBoost's 10th and 90th percentile scores. Every adaptive switch requires a width above ten, so all 1,403 automatic predictions match XGBoost. One of those predictions was still more than 50 samples off.

**Automation rates varied by acquisition.** Across the seven grids, the fraction passing the strict filter ranged from 1% to 99%. The flags do not give a calibrated probability that an individual prediction is correct. Before automating a new acquisition, check a random sample of unflagged curves as well as the flagged cases. Compare them with independent human marks. We have not measured accuracy after human correction.

The [review counts](benchmarks/adaptive_review.csv) and [validation report](docs/VALIDATION.md) document the denominators. The seven groups informed model development. A new acquisition would give an independent test of the selected workflow. The bundled weights were refit on all training data.

## Run the demo

Use Python 3.13 for the reference CPU environment. From the extracted repository, create a virtual environment with `python -m venv .venv`. Activate it in PowerShell with `.\.venv\Scripts\Activate.ps1` or on Linux and macOS with `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt .
python -m afm_contact --self-test
python -m afm_contact examples/retractions.csv --method adaptive --review-policy strict --out outputs/contacts.csv --states outputs/states.csv --report outputs/review.html
```

The trained weights ship with the package. After the dependencies are installed, inference works offline on CPU. If you already installed the release wheel, skip the installation command. The `afm-contact` command and `python -m afm_contact` are equivalent.

The demo produces **six predictions, 1,836 state rows and four flags**. The adaptive picks in curve order are `138, 133, 91, 181, 148, 139`. Omit `--method adaptive` to report XGBoost's picks instead. Choose fresh filenames when repeating a command. Existing outputs are preserved.

### Route ambiguous curves to a person

Add `--review-policy strict` to a prediction command to write two separate queues alongside the full results. A curve qualifies for automatic processing when **both gap and width are at most 10 samples**. The policy leaves the chosen contact and state sequence unchanged.

| Demo output in `outputs/` | Contents |
|---|---|
| `contacts_automatic.csv` | Curves 1 and 3. Use this file for downstream automation. |
| `contacts_review.csv` | Curves 2, 4, 5 and 6. Check these against the original signals. |
| `contacts.csv` | All six predictions with `automatic`, `review`, `review_policy` and `review_reason`. |
| `review.html` | Offline editor containing all six curves. Select **Flagged only** to focus on review cases. |
| `states.csv` | Optional sample states for **all** curves. Filter by `trace_id` from the automatic CSV before using these states downstream. |

Each curve appears in exactly one queue. The `review_reason` field records `gap`, `width`, `gap+width` or `none`. The viewer includes every curve and prioritizes flagged cases, then larger gaps, within each block.

The queue filenames follow `--out`. Override either with `--automatic-out` or `--review-out`. Without `--review-policy strict`, the standard policy flags only curves 5 and 6 in the demo and writes separate queues only when requested. Both policies work with XGBoost and adaptive predictions.

### Correct contacts and export the final CSV

1. Open the HTML file created by `--report`. Select **Flagged only** to focus on the review queue. You can also inspect and correct automatically accepted contacts.
2. Choose **Keep prediction** to confirm the displayed model pick. To change it, click the force trace or enter a whole sample from 1 to 306, check the preview and choose **Save correction**. With the plot focused, use the arrow keys and press Enter to preview a sample. Inspecting model buttons or hovering leaves the saved decision unchanged.
3. Use **Next pending** to find the next unresolved curve, or enable **Auto-advance** to move on after each decision. **Cancel edit** discards an unsaved preview. **Undo** removes a saved decision and reopens a flagged curve.
4. Choose **Save progress** before leaving. The downloaded JSON stores the decisions. Open the same report and choose **Resume** to load that JSON. The browser keeps current edits in memory and the original HTML stays unchanged.
5. Once every flag is resolved, choose **Export final CSV**. The browser downloads `contacts_final.csv` with **one row per input curve**, including all automatic predictions, in original prediction order. Filters and the displayed block do not limit export.

For a quick test, change synthetic curve 5 from sample 148 to 144 and confirm the other three flags. The six exported rows will include two automatic, three confirmed and one corrected contact. The example change demonstrates editing and has no ground truth.

| New column | Meaning |
|---|---|
| `review_status` | `automatic`, `confirmed` or `corrected` |
| `final_point` | One-based contact sample to use downstream |
| `final_x_nm` | Measured displacement at that sample, blank without an x axis |
| `final_force_nN` | Measured force at that sample |

The CSV preserves the original prediction fields and routing flags for comparison. Use the `final_*` fields for analysis. The separate `--states` output describes the original predictions. For reviewed labels, assign state 0 before `final_point`, 1 at it and 2 afterward.

**Large scans.** Up to 5,000 curves fit in one self-contained report. Above that threshold, keep both `review.html` and `review.html.afmdata`. Open the HTML in a current browser and select its companion file when prompted. The viewer reads and verifies blocks of up to 256 curves locally. **Next pending** searches across blocks. Use **Trace ID** to jump to an individual record. Keep the files, drafts and exports private. Regenerate older read-only reports with version 1.2.0 or later.

## Predict on an acquisition

Use one complete **306-sample retraction** per curve in acquisition order. The CSV has one row per sample with these fields.

| Field | Meaning |
| --- | --- |
| `curve_id` | Unique curve identifier within this file |
| `point_index` | Each integer from 1 to 306 exactly once per curve |
| `x_nm` | Displacement in nm, decreasing in retraction order |
| `force_nN` | Finite, calibrated force in nN |
| `pixel_index` | Optional pixel identifier, constant within each curve |

Prediction ignores any existing `state` column. Flat curves, incomplete sequences and reversed displacement axes are rejected. The input should match the training calibration, orientation and sampling. The software does not convert detector counts, extract a retraction from an approach/retraction pair or resample signals.

```sh
python -m afm_contact scan.csv --out outputs/scan.csv --review-out outputs/scan_flags.csv --report outputs/scan.html
python -m afm_contact scan.csv --method adaptive --review-policy strict --out outputs/alternative.csv --report outputs/alternative.html
```

For a large acquisition, supply a floating-point NumPy array in nN with shape `(curves, 306)` or `(306,)`. The optional x coordinate array in nm can have one axis or one per curve. NumPy input is memory-mapped and processed in batches. CSV input is loaded into memory. Without an x axis, displacement results are blank.

```sh
python -m afm_contact force.npy --x-nm x_nm.npy --batch-size 256 --out outputs/map.csv
```

### Python API

```python
import pandas as pd
from afm_contact import predictor

df = pd.read_csv("examples/retractions.csv")
force = df.pivot(index="curve_id", columns="point_index", values="force_nN")
predict = predictor(method="adaptive", review_policy="strict")
result = predict(force.to_numpy(dtype=float))
result.index = force.index
automatic = result.loc[result.automatic]
queue = result.loc[result.review]
print(automatic[["predicted_point"]])
print(queue[["predicted_point", "gap_samples", "xgb_width", "review_reason"]])
```

Use `predictor()` for the default XGBoost selection. The API accepts a two-dimensional array and returns one row per input row. The CLI also maps positions back to measured values and identifiers. For GPU inference with an existing CUDA-enabled PyTorch environment, use `--device cuda:0` or `predictor(device="cuda:0")`.

## Interpret the output

- **Default prediction.** `predicted_point` is the one-based XGBoost boundary unless you choose `--method adaptive`. `predicted_force_nN` and `predicted_x_nm` come from that exact sample. The separate `xgb`, `cnn`, `pretrained` and `adaptive_point` columns preserve the alternatives.
- **State sequence.** `--states` writes all samples with state **0 before contact, 1 at the selected sample and 2 afterward**. Each valid curve has exactly one contact.
- **Review.** `gap_samples` measures the distance between the XGBoost and pretrained U-Net picks. `switch` records whether the adaptive pick differs from XGBoost. Inspecting a model in the viewer leaves the saved result unchanged.
- **Privacy.** Generated reports and companion files include source basenames, identifiers, force and position values. Only the synthetic example and aggregate benchmark tables are included here.

The models always return one contact. They have not been validated on approach curves, contact-free signals or for real-time control.

## Reproduce and inspect

- [Validation report](docs/VALIDATION.md) covers the seven groups, difficult curves, noise trials, training losses and aggregate tables.
- [Optional training recipe](training/README.md) refits the final models on user-supplied data. Original raw scans and annotations are excluded.
- [Model card](docs/MODEL_CARD.md) explains the architecture, decision logic and limitations.

From the repository root, run the tests and regenerate the figures with these commands.

```sh
python -m pip install ".[test,figures]"
python -m pytest -q
python benchmarks/plot.py
```

To include the offline editor and download tests, install the optional browser tools before running pytest.

```sh
python -m pip install ".[browser]"
python -m playwright install chromium
python -m pytest -q tests/test_viewer.py
```

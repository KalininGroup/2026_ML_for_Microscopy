# Figure 2 · Identical scans, different estimates

On the second set of 96 shifted windows, **the starter chose every scan for both methods**. The controller's readout reduced mean absolute error (MAE) from 13.196 to 2.669 percentage points (pp) at the same 518.4 dwell units. It came closer to the annotation on 78 windows and did worse on 18.

![Figure 2. Mean absolute error by specimen with the starter's scan choices](figure2.svg)

## Reproduce the four rows

From the repository root, run the following with Python 3.13. The quick check uses only the standard library and the measurements in this package. It works offline.

```sh
python3 -m sem319.figure2
```

Open the new directory printed at the end. Use `--output PATH` to choose a new or empty directory.

| Output | How to check it |
|---|---|
| `figure2.svg` | Compare the four rows with Figure 2 on page 2 of *When Is One Scan Enough?* |
| `figure2_pairs.csv` | Inspect each crop, image hashes, gate risk, purchases, dwell, both estimates, report flag, annotation and absolute errors. A positive `improvement_pp` favours the controller. |
| `figure2_summary.csv` | Recount the 32 windows per specimen and the 96 pooled windows. The CSV retains full precision. |

## How to audit a pair

1. Filter [locations](../data/locations.csv) to `panel=shift2` (set B). Each of the 12 fields has eight 1,024 × 1,024 windows. Match by **scan, panel and window**. The [field index](../data/fields.json) gives the specimen, scan IDs and dwell prices.
2. Within each specimen and window number, rank four short BSE scans by the [starter's estimated error](../reference/starter_shift2.csv), largest first. Break ties in the original field order. Buy long BSE on the top two. The 24 groups yield 96 short images and 48 long images. The short exposures cost 38.4 units and the repeats cost 480. Neither method receives an SE view.
3. On a short-only purchase, compare the starter's short Otsu fraction with `quick_cap`. On an upgrade, compare its long Otsu fraction with `long_all`, the controller's guarded long readout with access to the original short scan. The [pairing code](../sem319/figure2.py) checks coordinates, pixel hashes, views and charges. The quick check uses [archived alternatives](../reference/decisions.csv) from [controller d1b71f5](https://github.com/ranKirito/Microscopy_319/tree/d1b71f55d7ca8ea33730298ffe0fd97449fbb729).
4. For each estimate, compute `100 * abs(estimate - reference)` in pp. Average across all windows, including 24 provisional controller estimates. The pooled reduction is `100 * (1 - controller_MAE / starter_MAE)` = **79.77%**, rounded to 80% in the paper. Rounding happens after aggregation.

**Check a regression.** In `figure2_pairs.csv`, filter to scan 708, window 1. Both methods used the same short image and long image 707. The expert marked 20.16%. Otsu estimated 21.63% and the controller 12.68%. That window adds 1.467 pp and 7.481 pp respectively to the two error sums.

**Why Table 2 differs.** The adaptive `unified` policy chooses its own follow-ups. Its 12 long BSE and six short SE purchases give 2.541 pp at 160.2 dwell units, with 28 estimates withheld. Figure 2 isolates the change in estimation at the starter's fixed purchases. Both analyses use overlapping windows on familiar fields, with one specimen per treatment.

## Recompute the underlying readings

**Controller from saved maps.** Install [the replay dependencies](../requirements.txt) and run `python -m sem319 --full --verify`. This recomputes both controller alternatives from score maps, scores them against the packed annotations and regenerates the same three files. The [notebook](../replay.ipynb) displays the plot when `FULL = True`. To refit the probes and re-encode the images, use the [full pixel rebuild](rebuild.md) with `--full` on both steps.

**Starter from original pixels.** The pinned [starter](https://github.com/DL4EM/michack3-reliable-sem/tree/9521d94c5ecef9b7bf823643dae11a317b577593) and HCCI images are only needed for this optional check. In an activated Python 3.13 environment, use these commands from the repository root. If you have already prepared that checkout, pass its directory to the last command.

```sh
python -m pip install -r requirements.txt Pillow==12.3.0 openpyxl==3.1.5
git clone https://github.com/DL4EM/michack3-reliable-sem.git starter
git -C starter checkout --detach 9521d94c5ecef9b7bf823643dae11a317b577593
(cd starter && PYTHONPATH=src python -m reliable_sem.download)
python -m sem319.figure2 --starter starter
```

The [starter replay](../sem319/starter_shift2.py) checks the source digest and field index, fits the original Otsu model and quality gate on eight donor centres per fold and runs the gate on the held specimen's four fields at each shift. It evaluates long crops only for the 48 selected windows. The new `starter_shift2.csv` contains the predictions before scoring. The check compares all 96 rows with the released input, allowing less than 1e-8 pp of numerical variation in the risk score. This mode uses the archived controller readings. [Image preparation and archive fallback](rebuild.md) · [Data credits and terms](sources.md)

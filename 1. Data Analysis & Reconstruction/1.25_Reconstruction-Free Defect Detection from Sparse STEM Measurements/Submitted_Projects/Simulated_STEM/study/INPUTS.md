# Input and output guide

Start with [the physical reader example](README.md#run-the-example). The commands below run from `study/` in that environment and reuse its shell variable `WORK`. If you followed the [root quick start](START-HERE.md), run `cd study` once before continuing. Use local trusted files, anonymous IDs and a new destination each time. Reports and coordinate lists can contain private information.

## 1. Recorded sparse field

To check the format first, try the [worked example](example/README.md). It includes a project-generated 20% CSV, planted sites and scored coordinates. The example uses its own identifiers and a synthetic lattice.

Use only a compatible 1,024 × 1,024 native raster with increasing positive image contrast, one approximately triangular monolayer, known polarity and a like-column spacing near 16 pixels. Preserve the linear intensity scale and original orientation. Different detector response, overlapping layers, specimen movement, cropping, clipping or contrast inversion can invalidate the fit. Do not search over image rotations, IDs or sample positions to obtain a result. This is offline software without a microscope control interface.

The sampling mask must already match the original observations. Recreate the expected support as a Boolean array, then compare your own saved packet against it. Here the matching packet is the drawing made by the quick start.

~~~sh
python -IB run.py mask --field-id 1 --fraction 20 --out "${WORK:?}/mask.npy"
python -IB run.py packet --field-id 1 --fraction 20 --arm both \
  --input "${WORK:?}/demo/packet.npy" --out "${WORK:?}/pair.json"
~~~

- **NumPy.** Use one C-order, little-endian float32 `.npy` array of shape (1024, 1024), indexed [row, column]. Store finite intensities at the prescribed positions and NaN everywhere else. No object arrays, stacked frames, trailers or compressed containers.
- **CSV.** Use UTF-8 with exactly the header `x,y,value`. Each measured position appears once. The first two columns are integer **indices** from 0 to 1023, with x the column and y the row. A file needs the entire prescribed support. A row such as `42,17,123.5` is meaningful only if that position belongs to the mask. Omit all unsampled positions.
- **Identifier.** Use the original unsigned 32-bit integer assigned before sampling. It determines the mask. Choose `--arm direct`, `--arm completed` or `--arm both`. The optional `--library` accepts only a local trusted 20% build.

| Percentage | Distinct addresses | Interleave slope | Residues out of 40 |
|---|---:|---:|---|
| 10 | 104,858 | 3 | 0, 10, 20, 30 |
| 15 | 157,286 | 4 | 0, 6, 13, 20, 26, 33 |
| 17.5 | 183,501 | 3 | 0, 5, 12, 17, 22, 29, 34 |
| 20 | 209,715 | 2 | Every fifth residue from 0 |
| 25 | 262,144 | 7 | Every fourth residue from 0 |

These are predefined project masks. [Mask generation](core/readers/compare.py) fixes a phase for each 128-row strip from the ID and number of residues. It applies an exact-count correction. The five fractions need not be nested. Never infer the support from intensities or substitute a nearby count.

**Read the JSON.** The `outputs` object contains each requested reader. A status of `issued` with count zero means no flagged site. A status of `withheld` with count null means the estimate failed. Both can accompany exit 0. Invalid format, wrong support or an unsuccessful invocation exits nonzero. Only interpret complete files after successful execution. Positions in `sites` are continuous x and y in native pixel units. The first pixel center is (0.5, 0.5), distinct from the CSV index (0, 0). Scores are intensity-deficit statistics, with no probability interpretation. `fallback` indicates a return to reference arithmetic during native processing. `list_limit` diagnoses strict rank-one reachability. A blocked one-site list can still include a correct target in a longer list.

## 2. Full fields with independent labels

The grouped comparison masks a saved dense image before calling either detector. For each field it evaluates all five fractions twice. The native and noise-added variants share their parent, mask and labels. Only the measured intensities receive the extra Gaussian perturbation, with standard deviation 25% of their measured spread. This is a digital stress test.

~~~sh
python -IB run.py benchmark --manifest "${WORK:?}/demo/fields.csv" \
  --out "${WORK:?}/grouped" --review-ms 10 --false-ms 30 --miss-ms 50 --withdraw-ms 40
~~~

Replace the manifest with your own CSV. This example assumes separately supplied files under an `inputs` folder beside the CSV.

~~~csv
field_id,group,role,image,labels
1,reference-A,train,,
2,session-B,evaluation,inputs/field2.npy,inputs/field2.txt
3,session-B,evaluation,inputs/field3.png,inputs/field3.txt
~~~

Assign unique field IDs and keep all relatives of a specimen, sequence, crop or rendering in the same group and split role. Group names start with an ASCII letter or digit and use at most 80 letters, digits, underscores, dots or hyphens. Roles are `train`, `monitor`, `calibration`, `excluded` or `evaluation`. Only evaluation rows are decoded. This evaluator does no training. Related files with different bytes require accurate human grouping. A hash cannot establish independence.

Use finite float32 arrays with the geometry above, or single-frame grayscale 8-bit PNGs. Labels are normalized, whitespace-separated YOLO rows `0 x_center y_center width height`, one per target. Centers are in [0,1), dimensions in (0,1]. A deliberately zero-byte reference designates a verified intact field. Never substitute a blank file for missing labels. Matching maximizes the number of distinct pairs within three native pixels and then minimizes distance. A location can match at most one reference.

- `report.html` displays results. `summary.csv` has thresholded (`cutoff` = Continuous), forced 40 and forced 150 rows. A forced quota includes false calls on blanks. `paired.csv` reports direct minus completion, with F1 sensitivity ranges from 10,000 paired group draws when supported.
- `views.csv` and `groups.csv` preserve misses, withdrawals and paired-view results. The local field screen requires 90% precision and 75% recall on both views. A call or withdrawal in either view is a blank incident. Undefined quantities are left empty.
- `run.json` records seeds, method, calibration boundaries and reader initialization. `inputs.csv`, `predictions.jsonl` and `references.csv` bind the measurements, ranked candidates and references. The first `flags` rows of each issued ranking form the proposed list.
- `costs.json` separates loading, prediction and evaluation. Median computation charges the mask, packet and that reader’s attempted analysis. Optional prices are nonnegative milliseconds added per inspection, with a surcharge for false calls, misses or refusals. All default to zero. Acquisition, beam motion, startup and storage remain external.

A failed run can leave an incomplete folder. Keep it separate and choose a new path after fixing the error. Only a complete run writes `results.sha256`. Verify both manifests from its output directory.

~~~sh
(cd "${WORK:?}/grouped" && shasum -a 256 -c inference.sha256 results.sha256)
~~~

## 3. Physical EMSeek replay

Supply your own authorized, unmodified [WSe₂ snapshot](https://huggingface.co/datasets/gary23ai/EMSeek/tree/8f4a987c78af743098459e5d467f2c1b5f5c11b3/atomic_defects/WSe2). For this specific retrospective comparison the image folder needs `87.png` through `107.png`. The box folder needs `87.txt` through `107.txt`. The [committed PNG and TXT hashes](core/emseek/source-digests.txt) fix the original bytes. Changing file encoding, line endings or IDs invalidates the replay. The numeric ID grouping lacks a verified specimen-family partition.

~~~sh
ROOT="/path/to/atomic_defects/WSe2"
python -IB run.py emseek --images "$ROOT/image" --boxes "$ROOT/bbox" --out "${WORK:?}/physical"
(cd "${WORK:?}/physical" && shasum -a 256 -c complete.sha256 frozen.sha256 predictions.sha256 grade.sha256)
~~~

The predictor seals the 210 pairs of readings before a separate scoring process opens labels. Check `summary.csv`, `paired.csv`, `decision.json` and `fit.csv`. The primary comparison is Continuous at 20%. The compact threshold representation preserves the strict decision boundaries at the 150 ranks for each arm and fraction. It cannot reproduce arbitrary original tail values or identical wall time. The fixed 4.25 rule is an internal historical control only. A failed replay may leave a partial directory. Keep it separate and use a new name after resolving the error. No valid result exists without the completion marker.

The physical replay uses no neural assets. The [archived CNN method](CNN-METHOD.md) documents the 107 original IDs, distinct cutoffs and evaluation protocol. The original fitting code and neural weights are excluded. Consult the [source and rights record](ATTRIBUTION.md) before acquiring or using any data.

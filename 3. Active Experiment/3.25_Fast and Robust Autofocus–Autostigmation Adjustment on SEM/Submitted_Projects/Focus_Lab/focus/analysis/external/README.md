# Which way should the stigmator move?

[Inspect all 29 settings](../../Direction.html) · [Protocol](Protocol.md) · [All scores](decision.json) · [Input data](https://zenodo.org/records/8416524)

The sign of a correction matters. If an initial jump goes the wrong way, a controller may have to spend its remaining images getting back. One image can mix the texture of the specimen with the effect of the optics. Two views on opposite sides of focus let us ask how that texture changes.

I tested the control signal on recorded images from Schubert et al., [DeepFocus](https://doi.org/10.1038/s41467-024-45042-3). I did not train or run the DeepFocus neural network. The outcome here is the **direction of the required astigmatism correction**. The archive cannot test every subsequent move our controller would request.

## What moved across datasets

I used 55 settings from 22 eligible calibration series in archive 0 to fit one orthogonal 2 × 2 matrix for the paired cue. An orthogonal matrix rotates or reflects the axes. Each comparator got its own fit from the same calibration settings. The seven series in archive 2 supplied the test. The acquisition settings use a perturbation of ±5 µm about each starting working distance.

| Input | Mean direction cosine on 29 brackets |
|---|---:|
| Difference of directional contrasts, calibrated | **0.990** |
| Minus image alone | 0.650 |
| Plus image alone | 0.555 |
| Constant calibration direction | 0.117 |
| Base image | −0.079 |
| Difference with the unmodified SEM-FASTGym matrix | −0.119 |
| Average of both contrasts | −0.278 |

A cosine of one means the two directions coincide. I weighted each series equally. The paired cue beat the best fixed single exposure in all seven series. Two series had just one eligible setting apiece. Removing the most influential series reduced the gain from 0.340 to 0.125 after reselecting the control. Weighting individual settings equally gave 0.981 versus 0.787. The 95th percentile of the 999 shuffled fits was 0.953. A random rotation can still align well by chance. The shuffle is a sensitivity check, not a population test.

| Material and series | Brackets | Pair | Minus image |
|---|---:|---:|---:|
| Neural tissue 0 | 2 | 0.9995 | 0.9078 |
| Neural tissue 1 | 4 | 0.9990 | 0.8902 |
| Neural tissue 2 | 1 | 0.9937 | −0.6316 |
| Neural tissue 3 | 3 | 0.9933 | 0.8669 |
| Neural tissue 4 | 1 | 0.9999 | 0.8965 |
| Tin on carbon 0 | 9 | 0.9791 | 0.8328 |
| Tin on carbon 1 | 9 | 0.9638 | 0.7879 |

The two stigmators share an image pair. Treat **56 correct signs out of 58** as a descriptive count over 29 paired settings. Both mistakes involved components smaller than one unit. The cue got 10/12 small components and 46/46 larger components right. The average of the two axes' balanced accuracies was 96.7%.

The working-distance target lay outside the bracket for 101 of the 130 test settings. Mean cosine fell to 0.704 there. All 130 together scored 0.771. This split used the target from metadata for evaluation. An operator cannot assume a local sharpness peak has bracketed the true optimum. Adding simulated Gaussian noise at either of the two planned intensities left the bracket cosine above 0.98.

## An important repeat in the test set

The two tin series contain different images at the same 40 offsets. Nine of those offsets qualify as focus brackets. The 130 test pairs therefore represent 90 distinct offsets, and the 29 brackets represent 20. Both sign mistakes occur at the same small Y correction, in pairs 17 and 26. With equal weight per distinct bracket offset, the cue got **39 of 40 component signs** and **both signs on 19 of 20 offsets**. The offset-weighted cosine was 0.986. This sensitivity check preserves the original series-weighted analysis.

I grouped by the target minus starting working distance in µm and the two stigmator corrections, rounded to five decimal places. No such triplet occurred across two different archives. [The offset table](offsets.json) records the groups. Recompute it with `python -I -B analysis/external/offsets.py DATA_FOLDER`. These offsets are distinct commands, not independent specimens.

## Checks that limit the claim

* The [second implementation](verify_direction.py) inferred the bracket from the recorded working distances and computed Sobel derivatives by array slicing. It reproduced 56/58 signs and the seven series means. In a follow-up check, a simpler normalized structure tensor gave 0.990 and 56/58. A single native scale gave 0.960 and 56/58. The data support the paired signal. They give no clear reason to prefer our particular four-scale formula.
* I applied the frozen transforms to archive 1 after the test. This separate [sensitivity analysis](additional.json) used 45 brackets in 17 series from the authors' training and validation collection. Cosine was 0.992 for the pair and 0.811 for the best single image, with 87/90 correct signs for the pair. Without realignment it scored −0.005. The other 125 settings scored 0.813 after alignment.
* I found no identical decoded triplet frames across calibration and test. Folders can still share specimens or acquisition conditions. Instrument identity, sign conventions, sample mix and optics could all affect transfer. The unmodified map's failure cannot isolate their effects.
* The calibration labels are real costs. No experiment here establishes a minimum number of reference settings, a universal calibration, or a hardware speedup.

## Reproduce from the ZIP files

Download the three dataset ZIP files from [Zenodo](https://zenodo.org/records/8416524). Leave them compressed. From the project root, replace DATA_FOLDER with their directory and use three new output directories.

```sh
python -I -B analysis/external/external.py DATA_FOLDER new-primary
python -I -B analysis/external/verify_direction.py DATA_FOLDER new-check
python -I -B analysis/external/sensitivity.py DATA_FOLDER new-series
```

The first and third commands verify Zenodo MD5 values. The last two read the archived primary decision for comparison. [Per-setting directions](pairs.csv) are unit vectors in instrument coordinates. All modern image features use the native image resolution.

I inspected metadata counts before setting the [decision rule](Protocol.md). The first extraction stopped before any scores because the CSV repeats filenames for unused post-series reference images. I filtered only those rows, retained the unique-name check for all base and perturbation images, and saved the [revised script digest](revision02.sha256) before the successful run. No scored triplet was lost. [The original lock](lock.json) contains the initial script digest. The second implementation and archive 1 results are follow-ups.

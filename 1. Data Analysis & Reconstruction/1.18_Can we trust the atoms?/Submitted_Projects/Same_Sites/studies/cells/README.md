# One centre, four corners

**Keeping the same nearest corner did not guarantee an accurate displacement.** The U-Net kept the same five fitted sites in 4,662 cells. In 151 of them a different corner became closest after Gaussian smoothing. Both measurements stayed within 10 pm of the fitted displacement in 79 of those cases. In 2,122 of the 4,511 cells where the closest corner stayed the same, the filtered displacement was outside tolerance. Some of those measurements already failed on the raw image.

[Open the viewer locally](Inspect.html) · [Executed notebook](Displacement.ipynb) · [Frozen choices](Protocol.md) · [Scored rows](results/cells.csv) · [Independent proposals and critique](reviews/Decision.md)

![Examples from the same field. In the first the nearest corner changes while both reads stay within tolerance. In the second the nearest corner stays closest but both reads miss the tolerance.](Cells.png)

Download the project and open `cells/Inspect.html` in a browser. In field sm_20_1, compare source rows **9496** and **3108**. The first is under “Closest site changed, vector passed”. The second is under “Closest site unchanged, vector failed”. These illustrations are the lower middle qualifying examples in recorded order. The viewer includes all cells and both detectors.

## The measurement

For each supplied five-site cell, take the centre position minus the mean of the four corner positions. The sign is the opposite of the source Pxy. We checked the relation in every file, then expressed the components as column and row with positive y down. Each component is measured in picometres. This is a geometric proxy. Neither the sign nor the magnitude establishes a physical polarization.

We reused 13 windows in five composition groups from one Sm-BFO library. The source provides fitted sites and cell membership. We excluded the earlier registration field. Of 6,140 centres in the analysis windows, 5,615 had all four supplied corners inside. The scale was 15.625 pm per pixel except for sm_7_0 at 31.25. We chose the 10 pm tolerance for this study. The [challenge's image-level scores](../identity/Identity.ipynb) remain separate.

The detector supplies a candidate set for every raw detection. The reference then identifies the centre to query. This measures a task with a known centre. Automatic site-type identification and transfer to new specimens remain open. No new model was fitted to these evaluation windows.

## Could we warn a user before accepting the displacement?

**The proposed ranking missed its target.** We held the per-field workload fixed at half of the linked candidates. A usable return needs all five correct raw sites, those same identities after filtering and a displacement error within 10 pm. The ranking adds the within-field percentiles of detector confidence and vector stability. We pooled successes and returns within each composition and averaged the five rates.

| Detector | Linked candidates | Selected | Proposed | Best filtered comparator | Gain |
|---|---:|---:|---:|---|---:|
| U-Net | 4,979 | 2,494 | 53.26% | Centre motion, 53.10% | +0.16 pp |
| Starter | 2,318 | 1,161 | 62.52% | Opposite-corner symmetry, 66.44% | −3.92 pp |

We required a gain of at least three percentage points, consistency across compositions and a positive result on the starter. For the U-Net the effect became −0.41 points after omitting the coarser field. Four of the five leave-one-composition-out comparisons were negative. The raw read on the same proposed U-Net queue reached 55.11%. Keep the original data. Smoothing alone offers no assurance of higher yield.

The starter’s higher conditional percentage comes with lower availability. Across all 5,615 target cells the linked U-Net procedure returned 2,476 usable filtered vectors and the starter returned 1,457. The [full comparison](results/analysis.json) includes all ranks, controls, field budgets, 5 and 20 pm sensitivities and the results without the coarser image.

## Did the order matter even with the right four corners?

This test compares each detector read **with the fitted reference**. It differs from comparing the two reads with each other. In the raw U-Net data, 807 cells had the right four sites but a different closest corner from the fitted layout. Of those, 500 exceeded 10 pm. The corresponding count was 1,533 of 4,306 where the closest corner agreed. These are pooled counts.

After averaging the two harm rates within windows and then equally across compositions, the excess error rate for a different nearest corner was **15.27 percentage points**. The difference was positive in every composition, ranging from 8.88 to 22.46 points. Omitting one composition at a time gave 13.5 to 16.9 points. The filtered comparison gave 16.89 points. We rejected the proposed five-point bound. A change of nearest site can accompany localization error even when the four-site set is correct. The calculation cannot establish which caused the other.

The reference gap matters. In the raw U-Net rows with less than 5 pm separating the two shortest fitted distances, the corresponding failure counts were 147/331 and 118/340. For gaps of at least 20 pm they were 95/96 and 973/2,603. This distinction uses reference information and cannot serve as a detector-only warning. The fifth-neighbour substitution exceeded 10 pm in all 4,306 raw U-Net pass cells. This checks geometry and code. It does not validate the reference.

## Does indexing improve the answer?

The design retrieves one detection in each of four estimated directions. A pooled template missed most units in the excluded calibration field. A symmetric template with a wider radius recovered all 354 full cells from the fitted calibration points. We fixed those settings before evaluation. [Calibration record](Calibration.json) · [Methods](Protocol.md)

Here each read independently receives a reference-nominated centre if present. A missing centre, rejected corner set or inaccurate estimate contributes zero successes. Average the window rates within each composition, then average the five composition rates. This differs from ranking the linked candidates.

| Read | Four nearest | Directional template |
|---|---:|---:|
| U-Net raw | 47.16% | 47.94% |
| U-Net filtered | 44.91% | 45.64% |
| Starter raw | 31.71% | 31.23% |
| Starter filtered | 33.60% | 29.07% |

The small U-Net advantage did not extend to the starter. The [per-read tables](results/per-read.json) report coverage, errors and reference displacement bands. In the earlier pixel-ranked U-Net spacing selections on **Sm-BFO**, 321 of 343 rejected neighbouring pairs with both endpoints assigned joined a centre to a real corner in the supplied layout. Only 129 of those 321 also preserved identity and met the earlier half-pixel spacing tolerance. This is a separate dataset from Wei. Neither cutoff replaces the other. [Pair details](results/unet-arms.csv)

## Exploratory follow-up after scoring

![Only 13 of 562 U-Net cells that crossed from passing to failing also switched closest corner. On a shared 2,112-cell subset, smoothing changed results in opposite directions at 10 pm.](Transitions.png)

Of the 562 U-Net measurements that crossed from passing to failing, **549 had the same nearest corner**. Smoothing also brought 208 back inside tolerance. The coarser field contributed 397 of the 562 losses. Excluding it left 158 with the same nearest corner among 165 losses. A switch-only alarm would miss most of the new failures.

On the 2,112 cells with exact assignments for both detectors, smoothing moved 104 U-Net measurements outside tolerance and rescued 70. It moved 87 starter measurements outside tolerance and rescued 379. This comparison selects cells both methods recovered. At 5 and 20 pm the U-Net net changes on that subset were positive. These observations motivate checking detector and tolerance together before choosing a filter. They do not establish an optimal filter. [Transition counts and group breakdown](Transitions.json)

## Replay

From this directory use Python 3.12. The first two commands use the standard library. The full replay needs NumPy and SciPy from the earlier study and a destination that does not exist.

```sh
python -I -B check.py
python -I -B transitions.py
python -m pip install -r ../identity/requirements.txt
python -I -B direct_check.py
python -I -B replay.py ../../cell-replay
```

The [local record](Lock.json) fixes the protocol, scoring code, source hashes and cell map. On 15 December 2026 the 26 proposal tables were sealed at 18:59:49 CET. Scoring began at 18:59:54 CET. The replay reproduced all 33 numerical outputs byte for byte. The dense distance check uses the saved point links and independently recalculates neighbourhoods and errors for 11,230 detector and cell combinations. These checks cover computation. We still need independently annotated specimens and estimates of reference uncertainty.

To rebuild the cell map from source, install h5py and run `python -I -B prepare.py SOURCE_DIRECTORY ../identity NEW_FILE.json` with the original HDF5 files from the record below. Compare the output with `cells.json`. To repeat the calibration on an unused copy of the folder, keep the original Calibration.json outside that copy and pass the source directory to `calibrate.py`. For the optional displays use matplotlib, pandas, nbformat, nbclient and ipykernel. Run gallery.py, figure.py, plot_transitions.py and book.py in sequence.

## Sources and contributions

- [Ghosh et al., Sm-doped BFO data](https://doi.org/10.5281/zenodo.4555979). Derived central windows, mapped coordinates, fitted vectors and annotated plots. Retain the [CC BY 4.0 attribution](https://creativecommons.org/licenses/by/4.0/). See [source and detector credits](../identity/Data.md).
- [Displacement analysis in BFO](https://www.nature.com/articles/s41524-021-00613-6) gives context for using surrounding sites. [Sang, Oni and LeBeau](https://doi.org/10.1017/S1431927614013506) discuss lattice indexing. [STEMGym](https://arxiv.org/html/2606.29592v1) describes the scale and unit-cell replay data. We make no claim to have invented these measurements.
- The cell study reuses earlier images, fitting information, detector software and readouts.

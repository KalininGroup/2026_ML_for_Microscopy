# Locating a beam deflector from spot displacement and width

[Two-page summary](../docs/Geometry-paper.pdf) · [YouTube film](https://youtu.be/r6HnwkEKMVk) · [Optional supplement](../docs/Geometry-supplement.pdf) · [Source and code](https://github.com/willsuan/electron-microscope-calibration)

[Two-page research paper](../docs/Geometry-paper.pdf) · [Precision supplement](../docs/Geometry-supplement.pdf) · [All 52 properties](../docs/Geometry-supplement.pdf#page=2) · [Article source](main.tex) · [Supplement source](supplement.tex)

The Level 3 solver estimates 52 properties from 102 images. The last four views refine three gun-deflector properties, namely position along the column, gain and rotation.

After training on 32 separate instruments, we tested the frozen correction on 63 simulated practice microscopes. Adding spot width and recalibrating reduced mean absolute axial error from **582 to 448 µm** compared with displacement-only regression. The paired reduction was 134 µm (95% bootstrap interval 79–196 µm). The 52-property score rose by 0.001121. Both fits used the same 102 images per instrument.

The lower mean error came with **54/63 covered positions versus 55/63** for the separately calibrated displacement-only control. The optional gun-current term entered 48/63 full fits and 46/63 control fits. None of the full fit’s position intervals reached a half-width of 200 µm or less at two reported standard deviations. A critical alignment needs independent verification.

The [full-fit audit](../docs/Geometry-supplement.pdf#page=2) lists normalized mean absolute error, mean interval half-width, coverage and identifiability counts for every property. It uses all 52 rows with `arm=full` in the accompanying repository’s `study/evidence/recovery/assessment/properties.csv`.

## How strong is the evidence?

The matched improvement over displacement-only ridge passed the prespecified test. The broader preference test failed on two counts.

- **False precision.** Relative to displacement-only ridge, the full fit removed four false precision claims and introduced one. The rule allowed no new claims with two-SD half-width at most 0.10 prior SD and absolute error above that tolerance.
- **Best of seven alternatives.** The score advantage over the highest-scoring rival was +0.000140. The paired 95% bootstrap interval of −0.000027 to +0.000297 crossed zero. This comparison reselected the best rival in each of 100,000 whole-instrument resamples. The separate 4 µm axial contrast compares the full fit against a fixed version omitting the extra gun-current term.

See `study/evidence/recovery/METHODS.md` and the `assessment/` tables there. The relevant rows are `total,best_7` in `contrasts.csv` and `distance` in `adverse.csv`. The decisions are recorded in `decision.json`.

## Build the documents

In this directory, run `sh build.sh` with pdfLaTeX, NewTX, TikZ and the standard packages in TeX Live 2025. The script compiles each document twice, sequentially, with shell escape disabled. Each LaTeX source includes all its vector artwork and tables. Building requires no network access, simulator, image data or other project files. The supplied file hashes can be checked before rebuilding with `(cd .. && shasum -a 256 -c SHA256SUMS)`.

## Find the code and evidence

Paths in this section start at the root of the accompanying research repository. Choose the appropriate route for the question.

| Task | Environment and starting point | Scope |
|---|---|---|
| Run the Level 3 solver | In a dedicated CPython 3.12.12 environment use `study/requirements-solver.txt` and the pinned MLM3 and EDMORE trees in `study/README.md`. From `study/`, run `python -IB upstream_check.py`. Follow the Level 3 launch instructions for `solve.py --level L3`, an authorized simulator endpoint and a fresh output path. | The earlier “Not metered” note in the launcher predates its metered engineering check on one repeated public fixture. See `study/SOFTWARE.md`. That check is separate from the 63-instrument comparison and hidden judging. |
| Verify the archived comparison | In CPython 3.12 with just the standard library, run `python3.12 -IBS science/check63.py` from `study/`. | Checks nine aggregate files, eight methods, 416 property summaries, 56 contrasts and two triple summaries. It cannot recover individual predictions or repeat the bootstrap. |
| Try the optical example | Use CPython 3.12.12 with the four packages in `study/requirements.txt`. From `study/`, run `python -IB demo.py --output ../example-fit.json` with a fresh filename. | The default input is manufactured. The saved `study/geometry.ipynb` also illustrates the comparison and a missed interval. Rerunning that notebook requires `study/requirements-notebook.txt`. |

The sign convention, feature definitions and guards appear in `study/science/METHODS.md`. The classical single-ray example and its independent scope are documented in `proof/README.md` and `proof/OneRay.lean`.

| Evidence | Repository files |
|---|---|
| Errors, scores, coverage and adverse events | `study/evidence/recovery/assessment/` contains `summary.csv`, `contrasts.csv`, `properties.csv` and `adverse.csv`. |
| Identifiability labels | `study/evidence/identifiability/released/ref_matrix.csv` and `study/evidence/identifiability/README.md` distinguish the 87-setting reference from the 102-image acquisition. Both the original and full fits labeled 251 of 315 reference-unresolved entries well identified, all upstream. The full fit labeled 63 coarse and one unresolved. The 87-setting reference omits the normalized current input available to our solver. |
| Separate development-only Gaussian process comparison | `follow-up/cross-fit.csv` and `follow-up/README.md` report an eight-fold comparison on the 32 training instruments. The Gaussian process fit camera discrepancy better but increased axial error relative to ridge. |

William Suan did not have access to experimental equipment. All instrument results concern simulations. See `CONTRIBUTIONS.md` for the author’s acknowledgment. Third-party credits are recorded in `study/ATTRIBUTION.md`.




## Compare the rebuilt PDFs

After running the build, compare the local outputs with the reading copies. A different TeX distribution or font version may change the bytes.

```sh
cmp Geometry-paper.pdf ../docs/Geometry-paper.pdf
cmp supplement.pdf ../docs/Geometry-supplement.pdf
```

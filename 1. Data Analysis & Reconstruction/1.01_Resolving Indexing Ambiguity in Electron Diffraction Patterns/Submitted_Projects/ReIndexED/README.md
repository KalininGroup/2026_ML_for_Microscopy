# ReIndexED

**Reindexing + Electron Diffraction.** ReIndexED resolves the a ≈ c indexing ambiguity in serial electron diffraction. It decides from intensities and uses only the unit-cell metric.

Machine Learning for Microscopy Hackathon 3 · Challenge 1.1, *Resolving Indexing Ambiguity in Electron Diffraction Patterns* (NanoMEGAS).

```bash
pip install -e .
reindexed run data/frames -o aspirin.hkl --report report
```

One command takes a folder of raw TIFF frames to a SHELX HKLF 4 file plus a per-frame report. It runs in about 1 s per frame on a laptop.

## The problem

Aspirin crystallises in P2₁/c with a = 11.429 Å, b = 6.597 Å, c = 11.395 Å, β = 95.750°. Because a and c differ by only 0.3 %, every reflection (h,k,l) has a near-twin:

```
T : (h, k, l) → (l, −k, h)        T = [[0,0,1],[0,−1,0],[1,0,0]],   T² = I
```

The twin lands almost on the same detector pixel. Up to |g| = 1 Å⁻¹ the two indexings differ by at most 0.5 px, so **geometry alone cannot decide**. Their intensities do differ: in X-ray data the correlation between I(h,k,l) and I(l,−k,h) is only 0.36.

ReIndexED indexes every frame geometrically. It then decides per frame between the two labellings, h or T h, by comparing the frame's intensities with the merge of all other frames. Finally it merges and validates.

**Data:**
- Serial ED of aspirin: 664 frames, about half usable.
- JEOL JEM-F200 at 200 kV (λ = 0.02508 Å), precession semi-angle 1°.
- 512 × 512 counting detector, 0.00583 Å⁻¹/pixel.

## Architecture

![ReIndexED data flow](docs/architecture.svg)

| Module | Layer | What it does |
|---|---|---|
| `quality.py` | Quality Gate | Finds spots (median background, 6σ threshold, chip-gap mask). Refines the beam centre from Friedel pairs. Drops empty or saturated frames. |
| `pseudosym.py` | Pseudo-Symmetry Detector | Searches all integer matrices M with entries in {−1, 0, 1} and det ±1 for MᵀG\*M ≈ G\*. The exact solutions give the lattice holohedry (2/m). The near-solutions give the ambiguity operator. **T is derived from the cell, not hard-coded**: distortion 0.0026, spots move ≤ 0.50 px. |
| `index.py` | Geometric Indexing | Builds spot pairs and TRIAD candidate orientations, keeping one hkl per symmetry orbit for the first vector. Scores all candidates in one vectorised pass and matches the best exactly with a KD-tree. Refines orientation, beam centre and camera scale by least squares, with an excitation-error penalty matched to the 1° precession. Reports a chance-corrected score against random orientations and the nearest zone axis. |
| `signal.py` | Signal Enhancement | Integrates at every **predicted** excited reflection, not only the detected spots. Uses a Poisson maximum-likelihood profile fit (Fisher scoring) on a radial background model. Fits the spot width by profile likelihood (unbiased). Self-calibrates the global camera scale over all frames. Keeps a summation-integration estimate beside each reflection for the dose-efficiency comparison. |
| `ambiguity.py` | Ambiguity Resolution | Wilson-normalises the amplitudes. Assigns h or T h to every frame by hard-assignment EM against the leave-one-out merge of the other frames, with 8 random starts. Each choice gets a margin, a correlation with each labelling and a bootstrap stability. The global labelling (all h vs all T h) is set from the summed geometric χ², then checked against the glide-plane absences, which overrule it when significant (`--glide c`). |
| `merge.py` | Physics-aware Merging | Applies the Lorentz-precession correction L = g·√(1 − (g/2R₀)²). Drops reflections cut by the precession cone. Down-weights frames within 2° of a zone axis (dynamical scattering). Does Huber-robust per-frame scaling and merges with σ = max(internal, external). |
| `validity.py` | Validity Layer | Computes CC½ by random half-splits in resolution shells, completeness, and an analytic theta-series check of the reflection list. Sets per-frame flags: weak indexing, zone axis, unstable or low-margin A/B choice, small overlap, rank disagreement. |
| `agent.py` | Claude Agent | Claude reads the quality report through tools. It re-runs weak frames with other indexing parameters, can leave out frames with a stated reason, re-merges, and writes a review. Optional Valency MCP for literature. |
| `feedback.py` | Acquisition feedback | Measures signal and dose gain, camera constant, ellipticity, beam position, zone-axis frames, preferred orientation, a precession-angle scan and completeness vs frames. Turns them into advice for the microscope operator, with significance checks. |
| `cli.py`, `report.py` | Output | HKLF 4 file, `report.md`, `report.json`, `frames.csv`, `unmerged.csv`, `summary.png` and `feedback.png`. |
| `simulate.py` | Test bench | Synthetic frames with a known answer, used for tests and `reindexed demo`. Not used by the pipeline. |

### Hardware sensitivity: same microscope, more signal, and feedback to the instrument

ReIndexED treats the microscope as part of the measurement. `signal.py` gets more out of the same detector, and `feedback.py` tells the operator what to change for the next run. Each recommendation in the report comes with its number and a significance check. It appears in `report.md` and `feedback.png`, and the Claude agent turns it into advice for the operator.

**More signal from the same electrons**
- **Integration at every predicted reflection**, not only detected spots: **3.0× the usable reflections** on the 664 real frames (40 vs 13 per frame with I/σ > 3).
- **Poisson maximum-likelihood profile fitting** matched to the electron-counting detector. For weak reflections it reaches the precision of conventional summation integration with **about half the electron dose**.
  - Measured against ground truth on simulated frames: 2.0×.
  - Estimated from the error model on the 664 real frames: 2.3× (about 44 % of the dose).
  - Less dose means less beam damage, which matters for an organic crystal like aspirin.
- **Unbiased spot width** from the profile likelihood (1.74–1.87 px for a true 1.80 px). The usual second-moment estimate gave 2.0–2.2 px and inflated every intensity by about 20 %.

**What the data say about the instrument**

| Measured from the frames | What it tells the operator |
|---|---|
| Camera constant (global self-calibration, ± standard error) | the corrected Å⁻¹/px to enter, if the error is significant |
| Ellipticity of the pattern (joint fit over all frames, bootstrap error) | projector/intermediate-lens astigmatism to correct |
| Direct-beam position per frame | descan quality: on the 664 frames the pattern moves up to 97 px between frames |
| Frames within 2° of a zone axis | dynamical scattering: tilt off-axis |
| Beam directions in the crystal frame (Bingham test) | preferred orientation and the missing wedge |
| Same orientations at other precession angles | reflections per frame, reflections two frames share, resolution limit |
| Completeness vs number of frames (fitted) | how many frames are needed, and the orientation-limited ceiling |

**Validated by injecting known errors** into 40 simulated frames:

| Injected | Recovered |
|---|---|
| ellipticity 1.20 % at 30° | 1.08 ± 0.05 % at 30.0° (about 10 % is absorbed by the per-frame orientation refinement) |
| camera constant +1.0 % | +0.88 ± 0.02 % |
| beam-position scatter 12.7 px | 12.7 px |

Correcting the recovered ellipticity lowers spot residuals from 0.59 to 0.39 px (cross-validated).

**On the 664 real frames** (`results/report.md`):
- 3.0× usable reflections; dose-equivalent gain 2.3×.
- Camera constant +0.06 ± 0.09 % (not significant: the calibration is right).
- **Ellipticity 0.59 ± 0.08 % at 108° (significant, 522 frames).** That is twice the 0.30 % difference between a and c, so geometry alone cannot set the global a/c labelling (see Results).
- Beam moves up to 97 px between frames (typical 58 px), with a slow drift of 15 px over the run.
- **Strong preferred orientation**: 24 % of beam directions lie within 30° of one axis (13 % if random; Bingham p = 8 × 10⁻¹⁸). The crystals lie flat on the grid; tilting the stage would fill the missing wedge.
- With these orientations, a 1.5° precession instead of 1° would sweep 2.4× the reflections per frame (271 → 639), raise the reflections two frames share from 18 to 41, and extend fully precessed data from 0.73 to 0.49 Å.
- Hit rate 89 %; 6 % of frames within 2° of a zone axis; about 37 merged frames reach 90 % completeness.

## Results

### Full dataset: 664 real frames

Run by the team on all 664 frames; outputs in [`results/`](results/) (`aspirin.hkl`, `report.md`, `frames.csv`, `unmerged.csv`, figures).

| Stage | Frames |
|---|---|
| Total | 664 |
| Kept by the Quality Gate | 589 |
| Indexed | 573 (median rms 0.98 px, 56 % of spots indexed, chance-corrected score 0.55) |
| A/B decided | 573: 270 relabelled to T h; median margin 2.0, median bootstrap stability 0.97 |
| Left out of the merge | 29 (unstable A/B decision, listed with the reason) |
| **Merged** | **544 frames → 129 027 observations → 2457 unique reflections** (multiplicity 52.5) |

- **Completeness 100 % to 0.73 Å.** The theta-series check of the reflection list agrees to 8 × 10⁻¹¹.
- **CC½ 0.68 ± 0.17 overall**: 0.73 to 1.5 Å and 0.45 at 1.5–1.2 Å. It is near 0.1 beyond 1.2 Å: at the 1° precession angle the high-resolution reflections are weak, which the precession scan above addresses.

**Physical check: the space-group absences come out right, though the per-frame decisions never see the space group.**

| Class | Must be | Mean I |
|---|---|---|
| 0k0, k odd (2₁ screw axis) | absent | 10 (k = 1, 3, 5, 7: 8, 19, 20, −7) |
| 0k0, k even | present | 443 ((0 2 0) 941, (0 4 0) 813) |
| h0l, h even, l odd (c glide) | absent | **19** |
| h0l, h odd, l even (its T image) | present | **276** |
| h0l, h odd, l odd (absent under either labelling) | absent | 22 |

T swaps the two middle h0l classes. If the A/B decisions were random, those two classes would have the same mean intensity. They differ 15×, and the class that must be absent is as weak as the reflections absent under either labelling (19 vs 22): no leakage from wrongly labelled frames is detectable.

**The global a/c labelling.** Flipping every frame at once leaves the intensities equally consistent, so the A/B step cannot choose between "all h" and "all T h"; that choice is the choice of which axis is called a. Geometry can only see the 0.30 % a/c length difference, and the pattern's measured ellipticity (0.59 %) is twice that: the summed geometric χ² favoured the wrong labelling. The c-glide absences decide instead. In 61 of 94 h0l pairs related by T, the member that must be absent is the weaker one (Wilcoxon signed-rank z = 4.3), so every frame was relabelled. This one global bit is the only place a space-group rule is used.

The merge was repeated from the run's CSV files with `reindexed remerge results`, after two fixes found on the full data: merged σ (an unweighted scatter term let nearly blank frames inflate them) and this global labelling. The intensities and the relative A/B decisions between frames are unchanged.

### Simulated serial ED with a known answer

Each frame is a random orientation of the aspirin cell, rendered with a Poisson-noise counting detector, the chip gap, a direct beam, a radial background and the 1° precession excitation band. The intensities come from a random, 2/m-symmetric structure with a resolution falloff and the P2₁/c absences (h0l with odd l, 0k0 with odd k). corr(I(h), I(T h)) is set to about 0.35, as in the X-ray data, and extra log-normal "dynamical" noise is added per reflection.

The A/B accuracy below is judged against the true hkl of every reflection.

| Frames | Spots per frame (median) | Dynamical noise | Indexed | A/B correct | Glide check of the global labelling |
|---|---|---|---|---|---|
| 60 | 36 | 50 % | 60 / 60 | **96.7 %** with absences, 98.3 % without | right, z = 8.4 |
| 150 | 25 | 70 % | 150 / 150 | **94.7 % and 95.3 %** (two random data sets) with absences; 98.7 % and 92.7 % without | right, z = 7.5 and 7.8; undecided without absences (z = −1.2), as it should be |
| 40 | 18 | 80 % | 40 / 40 | **97.5 %** without absences (1 frame left out as unstable) | – |

Across these runs 93–99 % of frames get the right labelling; the spread comes from the random data set, not the absences (the same seed with and without them moves the result both ways). The simulated CC½ is a noisy statistic here (0.19–0.62 between data sets), because a few strong reflections dominate it.

Position rms is 0.23–0.26 px and the camera scale is recovered to 0.1 %. To reproduce:

```bash
reindexed demo --frames 150 --counts 400 --noise 0.7 --seed 7 --out demo
```

The ambiguity layer alone was also tested on 300 synthetic frames with 40 reflections each. It reached 100 % consistency with independent intensities and 98.7 % when I(h) and I(T h) correlate at 0.8 with 50 % noise. In the unit tests, decisions marked stable (bootstrap ≥ 0.8) are right at least 97 % of the time.

### First look: the 5 sample frames from the challenge

| Frame | Spots indexed | rms (px) | Chance-corrected | A/B choice | Overlap with other frames | Bootstrap stability |
|---|---|---|---|---|---|---|
| …321717 | 44 / 51 | 0.96 | 0.86 | h (low margin) | 29 | 0.85 |
| …353651 | 27 / 33 | 0.96 | 0.81 | h | 32 | 0.98 |
| …359687 | – | – | – | empty, dropped by the Quality Gate | – | – |
| …364783 | 21 / 26 | 1.05 | 0.80 | left out of the merge (unstable) | 31 | 0.50 |
| …370693 | 26 / 45 | 0.70 | 0.57 | h (small overlap) | 13 | 0.75 |

- Indexing is fast and reliable: 0.1–0.5 s per frame, 81 % of spots indexed, chance-corrected score 0.81.
- 675 observations merge into 407 unique reflections with CC½ 0.40. The (0 1 0) reflection comes out ≈ 0, consistent with the 2₁ screw axis, which the method was never told about.
- **Four frames are far too few for the A/B decision**: each frame shares only 13–32 reflections with the others, and every A/B choice is flagged as low-margin. The full dataset supplies that overlap: a median of 270 reflections shared with the other frames (see above).

## Usage

```bash
pip install -e .                       # numpy, scipy, tifffile
pip install -e ".[plot,dev]"           # summary plots and tests
pytest -q                              # 21 tests, about 4 min
```

Main commands:

```bash
reindexed run data/frames -o aspirin.hkl --report report
reindexed pseudosym                    # shows T found from the cell alone
reindexed demo --out demo              # simulated data, known answer, scored
```

Options for `run`:
- `--cell a b c beta` (or six numbers), `--wavelength`, `--calibration`, `--precession`: defaults are the challenge values.
- `--merge-symmetry metric|friedel`, `--no-lorentz`, `--min-stability 0.6`, `--jobs N`.

Outputs in `report/`:
- `report.md`: the summary to read first.
- `frames.csv`: per-frame indexing, A/B choice, margin, stability, flags.
- `unmerged.csv`: every integrated reflection with its final hkl.
- `report.json`, `summary.png`, `feedback.png` (instrument feedback).

### Claude agent

```bash
pip install -e ".[agent]"
ant auth login                         # or set ANTHROPIC_API_KEY
reindexed agent data/frames -o aspirin.hkl --report report
```

The pipeline runs first and is deterministic. Claude (`claude-opus-5-5`, adaptive thinking) then works through local tools:
- `get_summary`, `list_flagged_frames` and `get_frame` to read the report;
- `rerun_frame` to re-index with other parameters (it keeps the new result only if more spots index at no worse rms);
- `exclude_frame` / `include_frame`;
- `finalize_and_report` to re-merge and rewrite the outputs.

Its review goes to `report/agent_review.md`, together with the list of actions it took. Server-side refusal fallbacks are on (`fallbacks="default"`).

With `--valency-url URL` (or `VALENCY_MCP_URL`, plus `VALENCY_TOKEN` if needed), Claude also reaches the Valency MCP server and cites papers in the review.

The agent loop is tested offline with a mock client. It has not yet been run against the live API from this repository.

## Design choices

- **Only the metric for every per-frame decision.** Indexing, the A/B decisions and merging read a, b, c, β and nothing else: no atomic positions, no space group. One global bit, which axis is called a, is set from the glide absences (above). The reference CIF was used only to validate the prototype and is not in this repository.
- **Why merge in 2/m.** The exact symmetry of the lattice metric (the holohedry) is 2/m. It is derived from the cell by `pseudosym.py`, not taken from the space group, so merging over it uses no extra information. `--merge-symmetry friedel` merges Friedel pairs only, if the organisers prefer.
- **Leave-one-out, not pairwise.** Two frames share few reflections, so each frame is compared with the merge of all the others. Amplitudes are Wilson-normalised per resolution bin. This removes the resolution trend, which otherwise biases the comparison towards whichever labelling overlaps more.
- **Honest uncertainty.** Every A/B choice carries a margin and a bootstrap stability. Frames with an unstable choice are left out of the merge and listed with the reason.

## Limitations

- Elliptical detector distortion is not modelled, only beam centre and scale.
- Dynamical scattering is down-weighted near zone axes, not corrected.
- Partial reflections are filtered by excitation error, not scaled.
- The global labelling (whole dataset as h or as T h) is equivalent to the choice of axes, a vs c. Intensities cannot fix it, and geometry is masked by the pattern's ellipticity; it is set from the glide absences, so it needs one space-group rule (`--glide`).
- High-resolution data (beyond 1.2 Å) are weak at 1° precession: CC½ ≈ 0.1 there.

## For the team: steps to submit

1. Put the 664 frames (TIFF) in `data/frames/` (not committed).
2. `pip install -e ".[plot,dev]" && pytest -q`
3. `reindexed run data/frames -o aspirin.hkl --report report`, then read `report/report.md`.
4. Optional: `reindexed agent data/frames -o aspirin.hkl --report report` (needs `ant auth login` or an API key).
5. Add `aspirin.hkl` and the `report/` files to the release or submission. Fill in the real-data numbers in `docs/summary.md`.
6. Record the 2-minute video with `docs/video_script.md`.
7. Submit at tally.so/r/rD64k2 before **Thu Dec 17, 2026, 11:59 PM EST**.

If the full data are not available in time, `reindexed demo` reproduces the simulated results above.

**If something goes wrong:**
- A frame that cannot be read is reported in `report/frames.csv` (column `quality` starts with `error:`); the run goes on.
- If the parallel run fails, it continues in one process automatically. You can also force that with `--jobs 1`.
- "no reflections could be merged": too few usable frames share reflections. Check `report/frames.csv`.
- Agent errors (credentials, network) leave the pipeline outputs intact. Run `ant auth login` or set `ANTHROPIC_API_KEY`, then try again.

## Repository layout

```
src/reindexed/   package, one module per layer
tests/           25 tests (pseudo-symmetry, theta, Lorentz, HKLF 4, ambiguity, end-to-end, feedback, agent)
docs/            architecture diagram, summary draft, video script
data/            local data only, not committed (see data/README.md)
```

## Team

- **Wilmer Gaspar Espinoza**: indexing, signal enhancement, ambiguity core.
- **Adewunmi Olaniyi**: packaging, CLI, Claude agent + Valency, summary and video.

## Credits

Ideas adapted from [spectral-identifier-v1](https://github.com/WilmerGaspar/spectral-identifier-v1) (MIT License, © 2026 Wilmer Gaspar Espinoza Castillo, Adewunmi Olaniyi, Pushpender Kumar, Eugenio Bustamante):
- the chance-corrected reliability score;
- cosine comparison of intensity profiles;
- the Ramanujan theta completeness check, extended here to monoclinic cells.

These ideas are re-implemented for electron diffraction in `index.py`, `ambiguity.py` and `validity.py`; no code was copied.

MIT License.

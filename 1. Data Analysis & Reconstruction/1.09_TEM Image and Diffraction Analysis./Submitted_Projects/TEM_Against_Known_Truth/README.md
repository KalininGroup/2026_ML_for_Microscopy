# Sheffield-younguns: Problem 1.9, Analysis Against Known Truth

## Project Overview
This repository holds the work of team **Sheffield-younguns** at the **Machine Learning for Microscopy Hackathon 3**
(15–17 December 2026), Problem 1.9 (TEM-view Challenge 3: *analysis against known truth*). Every image in the
challenge was simulated with the TEM-view microscope simulator.
Our task was to recover them as accurately as possible from the images alone, in two parts:

- **Part A: contrast transfer function (CTF).** Measure the **defocus**, **two-fold astigmatism** and **astigmatism
  angle** from 60 TEM images of gold nanoparticles on amorphous carbon, at four electron doses.
- **Part B: diffraction.** Identify the **specimen** (Au, Si or SrTiO₃) and measure its **lattice parameter** from
  32 electron diffraction patterns.

TEM-view's own reference CTF fitter scores about 85 on Part A. The challenge asked us to beat it and to show where
and why it loses accuracy.

### Authors
**Tamanna Mishra, Mridul Shrestha, Joseph Baylay, Nathan Berry, Joshua Berry**
*University of Sheffield, UK*

## Data
The organisers' data are in [`03-analysis-ground-truth/`](03-analysis-ground-truth/):
- `data/cases.csv`: one row per case, with the microscope settings (kV, Cs, pixel size, dose, camera length);
- `data/ctf/ctf-000.npz` … `ctf-059.npz`: the 60 Part A images (224 × 224 px, 200 kV, Cs 1.2 mm, 0.893 Å/px; doses
  of 50, 200 and 1000 e⁻/px and noise-free);
- `data/diffraction/diff-000.npz` … `diff-031.npz`: the 32 Part B patterns (camera lengths 600–2000 mm);
- `score_analysis.py`: the official scorer.

Because the truth is hidden, both parts built their own labelled data with the same simulator:
- **Part A:** a 200-image **test set** made like the challenge images (in [`Part_A/ctf_test_set/`](Part_A/ctf_test_set/)),
  a 10,000-image training set (on the team's shared Google Drive), and, on the HPC, **12.8 million** images generated
  on the GPU during training.
- **Part B:** simulated diffraction patterns at a range of temperatures (90 K - 1200 K) and with a miscalibrated camera length.

## Objectives
- Beat TEM-view's reference CTF fitter on Part A, and explain where and why it loses accuracy.
- Identify every Part B specimen correctly and measure its lattice parameter.
- Test every method against known truth before using it on the challenge data.
- Produce a single submission file, [`predictions.csv`](predictions.csv), with all 92 answers.

## Part A: defocus and astigmatism (CTF)

1. **A test set with known answers.** 200 images matching the challenge's simulator settings, noise statistics and
   file formats. The organisers' scorer runs on it unchanged.
2. **Diagnosing the reference fitter (88.4 on our test set).** It loses points in three ways:
   - a systematic defocus bias of about −1.1 nm, caused by the missing amplitude contrast in its CTF model;
   - overestimated small astigmatism;
   - 7 wrong-ring failures at large astigmatism.
3. **An improved physics-based fitter** adds the missing phase offset and a global search. On its own benchmark it
   reaches 95.8 against the reference's 88.1.
4. **A CNN trained on a laptop.** 10,000 simulated images, 1.9 M parameters: scores 91.3.
5. **A CNN trained on a HPC.** An exact GPU copy of TEM-view's image formation, so every training
   batch has brand-new optics and fresh noise. A ResNet-18 on the full-resolution power spectrum was trained on
   12.8 million images: scores 99.4.
6. **Physics refinement.** Refining the CNN's answer with the classical fit makes it worse: scores 96.1.

## Part B: specimen and lattice parameter (diffraction)

1. **Spot fit.** Find the pattern centre and the diffraction spots, convert spot distances to |g|, index them for each
   candidate crystal (FCC Au, diamond Si, simple-cubic SrTiO₃) and fit the lattice parameter. Keep the candidate that
   explains the most spots.
2. **Testing against simulated truth.** The spot fit was tested at room temperature, at other temperatures and with a
   miscalibrated camera length. Findings:
   - long camera lengths leave few spots to measure;
   - wrong answers were biased towards SrTiO₃, because simple-cubic indexing allows every spot spacing;
   - silicon can look like SrTiO₃ down some viewing directions (5.431 Å / √2 = 3.840 Å);
   - Gaussian spot fitting does not improve the lattice parameter.
3. **Template check.** Each challenge pattern is compared with simulated patterns of each specimen at the same camera
   length. This fixed every remaining misidentification in the tests: 60 of 60 room-temperature patterns were
   identified correctly (score 99.3, up from 85.9). On the 32 challenge patterns the template match agrees with the
   spot fit on every specimen.

## Results

| Part A method (our 200-image test set) | score | cases below 50 |
| --- | --- | --- |
| TEM-view reference fitter | 88.4 | 7 |
| Local CNN | 91.3 | 1 |
| HPC CNN + physics fit with amplitude contrast | 96.1 | 0 |
| **HPC CNN** | **99.4** | **0** |

The HPC CNN scores 99.1–99.6 at every dose, including 50 e⁻/px. Its median errors are 0.13 nm in defocus and
0.09 nm in astigmatism, against tolerances of 5 nm and 3 nm. Images corrected with its numbers are as close to the
true specimen as images corrected with the true values (correlation 0.861 against 0.862).

| Part B test (simulated, known truth) | patterns | spot fit: score (specimen right) | + template check: score (specimen right) |
| --- | --- | --- | --- |
| Room temperature | 60 | 85.9 (87 %) | **99.3 (100 %)** |
| Other temperatures (90–1200 K) | 48 | 91.1 (92 %) | **98.2 (100 %)** |
| Camera length miscalibrated by ±1 % | 30 | 50.5 (90 %) | **55.6 (100 %)** |

The template check fixed every wrong or missing specimen, mostly gold at long camera lengths, where few spots are
visible. At room temperature the lattice parameter's rms error is 0.0025 Å, against a tolerance of 0.02 Å. A 1 %
camera-length error shifts it by about 0.04 Å, which is why the third test stays low. On the 32 challenge patterns,
the spot fit and the template match agree on every specimen (template correlation 0.98–1.00).

## Future Directions
- **One CTF model for any microscope** (Part A, *not part of the submission*):
  [`Part_A/Future_work_general_CNN/`](Part_A/Future_work_general_CNN/). A second HPC run trained one network for
  random uncorrected microscopes (60–300 kV, Cs 0.5–3 mm, a range of pixel sizes, under- and overfocus, several
  specimens):
  - **87.8** on gold on carbon across random microscopes, where the challenge-only model scores 0.9;
  - **95.6** against 94.5 for the challenge-only model on new areas of the challenge specimen.

  Its weak points are specimens other than gold on carbon and very low doses. The next steps are more specimen
  variety, hyperparameter tuning, and a small toolkit around the trained model.
- **Real micrographs:** test on experimental images, where the simulator's specimen and noise model no longer hold
  exactly.
- **Part B:** a miscalibrated camera length still biases the measured lattice parameter (about ±0.04 Å for a 1 %
  error in the tests), so a calibration standard would be needed on a real microscope.

## Code Structure
**Files & Notebooks**
- `predictions.csv`: **the team's submission**, with all 92 answers (60 Part A rows, 32 Part B rows).
- `03-analysis-ground-truth/`: the organisers' challenge data and scorer (unchanged).
- `Part_A/`: CTF, defocus and astigmatism ([folder README](Part_A/README.md)).
  - `Part_A_1_local_CNN.ipynb`: builds the 200-image test set and the 10,000-image training set, diagnoses the
    reference fitter, and trains and scores the local CNN.
  - `Part_A_2_HPC_CNN.ipynb`: analyses the HPC-trained CNN, tests physics refinement, shows CTF correction, and
    writes the final Part A predictions.
  - `Part_A_physics_fitter.ipynb`: the physics-based fitter with a phase offset and global search (Mridul Shrestha),
    with its outputs `predictions_partA_improved.csv` and `Part_A_per_case_scores.png`.
  - `HPC/`: `gpu_ctf_images.py` (GPU image generator), `train_ctf_cnn.py` (training script),
    `exit_wave_au_20nm.npz`, and `models/resnet18_full.pt`, **the submitted model**, with its training history.
  - `models/cnn_v1.pt`: the local CNN.
  - `ctf_tools.py`, `ctf_pipeline.py`: shared helpers (loading, display, scoring, model loading, physics refinement).
  - `predict_part_a.py`: writes `predictions.csv`, merging the 60 Part A rows with Part B's 32 rows.
    `part_a_info.json` records the model used.
  - `ctf_test_set/`: our 200 test images with their true answers, and saved predictions.
  - `Future_work_general_CNN/`: the general-microscope model (future work, not part of the submission).
- `Part_B/`: diffraction ([folder README](Part_B/README.md)).
  - `Part_B_Notebook.ipynb`: spot fit, tests against simulated truth, template check, and the final Part B answers.
  - `predictions_partB.csv`: the 32 Part B answers, written by the notebook.

---

## Installation
```bash
git clone https://github.com/Bezz129/Sheffield-younguns-Challenge1.9.git
cd Sheffield-younguns-Challenge1.9
pip install numpy scipy pandas matplotlib torch jupyter
```
Steps that run the simulator (rebuilding test sets, running TEM-view's fitter, Part B's simulations) also need
Node.js and the hackathon's simulator and kit, cloned **next to** this repository:
```bash
cd ..
git clone https://github.com/Advanced-EM/TEM-view.git
git -C TEM-view checkout 54f8bba11a448ea0872020695580ede2923d27b8
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026.git
```

## Usage
- **Reproduce the Part A predictions** (a laptop is enough; no simulator needed):
  ```bash
  cd Part_A
  python predict_part_a.py          # writes ../predictions.csv: Part A rows + Part B rows from ../Part_B/predictions_partB.csv
  ```
- **Score a method on the Part A test set** with the organisers' scorer:
  ```bash
  python 03-analysis-ground-truth/score_analysis.py Part_A/ctf_test_set/cnn_resnet18_full_predictions.csv \
         Part_A/ctf_test_set/TRUTH.csv --by-dose Part_A/ctf_test_set/cases.csv
  ```
- **The notebooks** run from their own folders. Part A's notebooks load saved data and models by default. Switches at
  the top of `Part_A_1_local_CNN.ipynb` regenerate each step.
- **Retrain the HPC model:** see the header of `Part_A/HPC/train_ctf_cnn.py` (SLURM example included).

## Conclusions
- **Part A:** the improved physics based fitter adds the missing phase offset and a global search. On its own benchmark it
   reaches 95.8 against the reference's 88.1. A ResNet-18 trained on 12.8 million simulated images scores **99.4** on a 200-image test set, compared to the reference fitters 88.4, with no    failures.
- **Part B:** a spot fit checked against simulated templates identifies every simulated test specimen correctly. On
  the challenge patterns, the template match and the spot fit agree on every specimen.
- **The final output of the project is [`predictions.csv`](predictions.csv)**: 92 rows, one per challenge case. It
  holds the 60 Part A answers (defocus, astigmatism, angle) from the HPC CNN and the 32 Part B answers (specimen,
  lattice parameter) from `Part_B/Part_B_Notebook.ipynb` (`Part_B/predictions_partB.csv`). `Part_A/predict_part_a.py`
  merges the two.

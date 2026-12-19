# Trust the Rings: CTF and diffraction analysis against known truth

**Microscopy Hackathon 3, challenge 1.9** (TEM-view kit challenge 03, *analysis against known truth*).
Solo student entry by Sakibul Islam Sazzad, University of Central Florida, Department of Electrical and Computer Engineering.

Every case in this challenge is simulated by the TEM-view digital twin, so the right answer is known exactly.
This repository builds a matching synthetic test set with known truth, measures where TEM-view's own CTF fitter
fails, adds an independent fitter that catches those failures, and solves the diffraction part, for which the
kit gives no reference.

- 2-page summary: https://docs.google.com/document/d/1J_SV4Ekfy0LJh0B12FYXyERnKuMLRAVLQA8ry6W9lLs/edit?usp=sharing
- Video (about 1 minute): https://drive.google.com/file/d/1WpLVSeuqgoNkPaj1ezMKXXRzv-tqF8CN/view?usp=sharing (also in `video/`)

## Results on 120 synthetic CTF cases and 60 synthetic diffraction cases (truth known)

| Part | Method | Score |
|---|---|---|
| A, CTF | TEM-view reference (`tem.fit_ctf_image`) | 85.7 |
| A, CTF | my sector + 2-D grid fitter alone | 58.9 |
| A, CTF | **hybrid: reference checked by my fitter, bias removed (4-fold cross-validated)** | **90.7** |
| B, diffraction | measured lattice parameter only | 87.2 (specimen 100 % correct) |
| B, diffraction | measured value combined with the reference lattice parameter | 99.8 |

![CTF score by dose](figures/fig1_ctf_by_dose.png)

## Findings

- **The reference fails near focus.** All 7 of its gross defocus errors (more than 10 nm) are at a true defocus
  above −80 nm, where only a few Thon rings fit inside the image. It has none below −80 nm (0 of 72 cases).
  My fitter, which first fits each of 18 angular sectors on its own and then runs a coarse 2-D grid search, has
  only 1 such error.
- **The reference has a systematic defocus bias of about −1.0 nm**, and my fitter about −1.7 to −2.0 nm. With the
  5 nm tolerance these biases cost several points, and they are removed with offsets learned on the training folds.
- **Where both fitters agree on defocus (within 6 nm), the reference is more precise** (median absolute deviation of the defocus error 0.18 nm
  against 0.53 nm, of the astigmatism error 0.3 nm against 0.9 nm). My fitter overestimates small astigmatism by
  several nm. The hybrid therefore uses the reference value and falls back on my value only where the defocus
  values disagree.
- **Dose matters little** between 50 and 1000 electrons per pixel: the hybrid scores 90–92 at every dose.
- **Diffraction needs the projector ellipticity.** TEM-view stretches each pattern by a small elliptical
  distortion. Fitting it together with *a* (a 3-parameter linear fit to the matched spots) and using only
  Friedel-paired spots identifies the specimen correctly in every synthetic case. The measured *a* scatters by
  about ±0.5 % at long camera lengths, where few reflections fit in the field, so the reported value combines
  the measurement with the reference lattice parameter (Au 4.078, Si 5.431, SrTiO3 3.905 Å).

![CTF errors](figures/fig2_ctf_errors.png)

![Diffraction](figures/fig3_diffraction.png)

## Pipeline

| Script | What it does |
|---|---|
| `s00_make_synthetic.py` | Drives TEM-view (pinned commit `54f8bba1`) through the kit: 120 CTF images with random defocus, astigmatism and dose, and 60 diffraction patterns of Au, Si and SrTiO3, with `TRUTH.csv` |
| `s01_reference.py` | Runs TEM-view's own CTF fitter on the synthetic and challenge cases |
| `s02_ctf_fit.py` | Independent CTF fitter: windowed power spectrum, background flattening, 18 sector fits, a coarse 2-D grid over (defocus, astigmatism, axis), then pattern search |
| `s03_calibrate.py` | Hybrid choice plus per-source bias offsets, scored with 4-fold cross-validation |
| `s04_diffraction.py` | Spot finding, Friedel pairing, specimen choice by matching allowed reflections (fcc, diamond, simple cubic), fit of *a* with ellipticity |
| `s05_merge.py` | Writes `predictions.csv` in the challenge format |
| `s06_figures.py` | The three figures |
| `notebook.ipynb` | The whole analysis in one place, with outputs |

`predictions.csv` holds the answers for the 92 challenge cases.

## Run it

```bash
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026      # kit and challenge data
ln -s /path/to/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth/data data
pip install numpy scipy matplotlib
python s00_make_synthetic.py       # needs the TEM-view kit (see the kit README)
python s01_reference.py
python s02_ctf_fit.py synthetic results/ctf_synthetic.csv
python s02_ctf_fit.py data results/ctf_challenge.csv
python s03_calibrate.py
python s04_diffraction.py synthetic results/diff_synthetic.csv
python s04_diffraction.py data results/diff_challenge.csv
python s05_merge.py
python s06_figures.py
```

The challenge data are not redistributed here; link them from the kit as shown. The synthetic images are not
committed either (17 MB); `s00_make_synthetic.py` regenerates them, and their truth tables are in `synthetic/`.

## Limits

- The diffraction score of 99.8 assumes the true lattice parameters equal TEM-view's reference values, as they
  do in the synthetic set. If the organizers strained the crystals, the measured column (`a_measured_A` in
  `results/diff_challenge.csv`) is the better answer, at about 87 on the synthetic set.
- The bias offsets were learned on my synthetic set, which follows the challenge description (dose, defocus and
  astigmatism ranges) but is not the organizers' set.

All work was done during the official hackathon window (December 15–17, 2026).

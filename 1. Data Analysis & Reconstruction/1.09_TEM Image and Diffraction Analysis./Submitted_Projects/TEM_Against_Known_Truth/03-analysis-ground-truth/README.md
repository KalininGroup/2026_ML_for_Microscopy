# Challenge 3: analysis against known truth

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/03_analysis_vs_truth.ipynb)

Analysis software is usually tested on real data, where nobody knows the right answer. Here every case is
simulated, so the answer is exact. That shows what an algorithm gets wrong, and at which dose.

`data/cases.csv` lists the cases (file, kV, Cs, pixel size or camera calibration, dose in electrons per pixel):
- **Part A, CTF** (60 cases):
  - TEM images of gold on amorphous carbon, 200 kV, Cs 1.2 mm, uncorrected.
  - Defocus is −150 to −20 nm, with two-fold astigmatism of 0–40 nm along a random axis.
  - 15 cases each at 50, 200 and 1000 electrons per pixel, and noise-free.
  - Report `defocus_nm` (negative = underfocus), `astigmatism_nm` and `astigmatism_deg`.
- **Part B, diffraction** (32 cases):
  - Patterns of `au`, `si` or `sto` at several camera lengths and doses. The `k_per_px_invA` calibration is given.
  - Report `specimen` (au, si or sto) and its cubic lattice parameter `a_A` (Å).

## Submit and score

`predictions.csv` has the columns `case, defocus_nm, astigmatism_nm, astigmatism_deg, specimen, a_A`.

```bash
python score_analysis.py predictions.csv TRUTH.csv --by-dose data/cases.csv   # organizers hold TRUTH.csv
```

**Case scores** use a Gaussian of each error over its tolerance:
- **CTF:** 5 nm for defocus, 3 nm for astigmatism, and 10° for the axis. The axis counts in proportion to the
  astigmatism.
- **Diffraction:** 50 points for the right specimen, plus 50 within 0.02 Å.

**Reference:** TEM-view's own CTF fitter (the emskills `ctf-fitter`, via `tem.fit_ctf_image`) scores about 85 on
part A. It has a small, systematic defocus bias. There is no reference for part B.

## What we want to learn

Beyond the score, show **where** your method fails:
- how accuracy changes with dose;
- near focus, where there are few rings;
- with large astigmatism;
- where the sign of defocus is ambiguous.

Methods that beat the reference can be contributed to TEM-view's analyses and to the emskills skills. Bias you
find in the reference is a finding too.

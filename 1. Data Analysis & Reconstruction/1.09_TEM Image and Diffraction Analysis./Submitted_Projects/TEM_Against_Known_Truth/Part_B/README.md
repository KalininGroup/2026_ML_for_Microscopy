# Part B: specimen and lattice parameter (diffraction)

The task: identify the specimen (Au, Si or SrTiO₃) and measure its cubic lattice parameter a from 32 simulated
electron diffraction patterns (camera lengths 600–2000 mm, with the reciprocal-space calibration k per pixel given for
each case). The score per case is 50 for the right specimen + 50 · exp(−(Δa / 0.02 Å)²).

**Read the notebook in this order:**

| section of [`Part_B_Notebook.ipynb`](Part_B_Notebook.ipynb) | what it covers |
| --- | --- |
| 1. Looking at the diffraction patterns | a gallery of the 32 challenge patterns and a closer look at one |
| 2. Finding the specimen and a from the spots | the **spot fit**: find the centre and the spots, convert distances to \|g\|, index them for each candidate crystal (allowed h² + k² + l² only), fit a within ±1.5 % of the textbook value, keep the candidate that explains the most spots |
| 3. Results on the 32 challenge patterns | the spot-fit answers; why long camera lengths leave few spots to measure |
| 4. Testing against simulated ground truth | three tests with known answers (room temperature, other temperatures, a miscalibrated camera length); findings: mistakes lean towards SrTiO₃, silicon can look like SrTiO₃ down some viewing directions (5.431 Å / √2 = 3.840 Å), and a 2D Gaussian spot fit does not improve a |
| 5. Improvement: checking against simulated templates | each pattern compared with simulated patterns of every specimen at the same camera length; all simulated test specimens then identified correctly (test scores 85.9 → 99.3, 91.1 → 98.2, 50.5 → 55.6) |
| 6. Final answers | **the final 32 predictions**, template-checked, and what the check changed (a for diff-009, 017 and 022; no specimen changed) |

**Code and data**

| path | what it is |
| --- | --- |
| `Part_B_Notebook.ipynb` | all of Part B's code: the spot fit (`find_centre`, `find_spots`, `spot_g`, `fit_lattice`, `analyse`), the simulated tests, the template library and `analyse_checked` |
| `predictions_partB.csv` | **the 32 Part B answers**, written by the notebook (the same columns as the submission, with the Part A columns blank) |
| `../03-analysis-ground-truth/data/` | the organisers' challenge patterns (`diffraction/diff-000.npz` … `diff-031.npz`) and `cases.csv` |
| `../Part_A/predict_part_a.py` | merges these rows with the Part A answers into the team's `../predictions.csv` |

The notebook runs from this folder. Sections 4 and 5 simulate patterns, so they need Node.js and TEM-view and the
hackathon kit cloned next to the repository (see the main README). The 75-template library is built in about 10 s.

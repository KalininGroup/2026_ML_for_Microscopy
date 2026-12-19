# Can we trust the atoms?
Entry of **Team Tilcayos** for challenge 1.18 of the *Machine Learning for Microscopy Hackathon 3* (2026).

**Question.** Does cleaning a STEM image improve the measured positions of atomic columns, and can we tell when it fails?

**Short answer.** Cleaning helps when there is noise, and the gain grows with the noise; on an already clean image a simple blur can still win. Our method, **AtomDuo**, cleans the image with two small networks, finds columns with the **unmodified official finder**, and then goes back to the **raw** image to check each one: **green** if it is likely real and the raw image supports it, **red** if someone should look at it. No atom is ever deleted. The checks work well on synthetic images and much less on real ones, and we report both.

| Read | What it is |
|---|---|
| [SUMMARY.md](SUMMARY.md) | Project summary, 2 pages |
| [WRITEUP.md](WRITEUP.md) | Full report: method, every result we win and lose, physics, what the data do not show, how we kept the test honest |
| [submission.ipynb](submission.ipynb) | The whole entry, start to finish, in one notebook |
| [submissions/](submissions/) | What the hackathon form asks for |

**Working notebooks (Google Colab).** Much of the work was done in these two notebooks:

| Notebook | What it is |
|---|---|
| [Team meeting notebook](https://colab.research.google.com/drive/12bIptzEFvhv_GS0q7Is6lY1BejiuAgpL) (in Spanish, 16 Dec 2026) | The problem and data, our model and which atoms to trust, the model leaderboard, whether cleaning is needed at each noise level, the hybrid loss, texture (lacunarity, fractal dimension), atoms in 3D, when not to believe the network, every improvement tried, and limits and next steps |
| [Experiments notebook](https://colab.research.google.com/drive/1DWPGETqTStycpIeQV9jmJjqFYfyX5xVp) | Sets up the repository in Colab, runs the offline example and the public experimental images, inspects reliability against coverage, and compares denoising models (including NAFNet) on a customised test |

## Results at a glance
`ladder` validation, 1152 synthetic images, same official finder for every input (`validation_results/`):

| Input to the finder | F1 (95 % interval) | Position error | Invented | Missed |
|---|---:|---:|---:|---:|
| Raw | 0.830 (0.807–0.850) | 0.737 px | 21 836 | 4899 |
| Gaussian blur (official baseline) | 0.960 (0.950–0.968) | 0.459 px | 716 | 4775 |
| **AtomDuo** | **0.992 (0.988–0.996)** | **0.273 px** | **386** | **721** |

These images were also used to choose the method. **Final evaluation, run once with the method frozen** (`final_results/`):

| F1 / position error | Raw | Gaussian blur | **AtomDuo** |
|---|---:|---:|---:|
| 10 experimental images | 0.944 / 0.410 px | 0.927 / 0.261 px | **0.964 / 0.210 px** |
| Synthetic test, 4848 images | 0.829 / 0.738 px | 0.956 / 0.461 px | **0.992 / 0.275 px** |
| Wei, 94 images of other materials | 0.286 / 0.993 px | 0.583 / 0.762 px | **0.858 / 0.466 px** |

Details, intervals, reliability against coverage and flags: `WRITEUP.md`, section 6.

## How it works
```
raw image -> AtomDuo -> official atom finder (unmodified) -> checks on the RAW image -> green / red
```
1. **AtomDuo.** Two small Restormers (3.0 M parameters each) see the same raw image. One returns a cleaned image; the other returns a heatmap with one identical spot per column. Their normalised outputs are averaged.
2. **Training.** `training` images with simulated noise that imitates the real one (Poisson counting, read noise, background grain and the horizontal scan trace we measured on real series). The loss penalises lost, invented and moved columns. Both networks were then fine-tuned on **unlabelled** real frames where we erased columns by hand, penalising any column drawn back.
3. **Official finder**, unmodified, so any difference comes from the image it receives.
4. **Checks.** Raw-image support `z` plus 19 other signals, combined by small decision trees into a confidence `p` per atom. Green needs p ≥ 0.9 and z ≥ 1 (a screening threshold, not a detectability criterion). The image confidence is the average of `p`.

## Use it
```python
from method import predict

p = predict(image)      # any 2D array
p.xy                    # column positions in pixels, (column, row)
p.confidence            # one value per atom, 0 to 1 (on real images: a ranking, not a probability)
p.image_confidence      # one value per image
p.green                 # True = green, False = red
p.checkable             # False: too few electrons to check anything, every atom is red
```

## Run it
**Notebook (Google Colab or local).** Open `submission.ipynb` and choose *Run all*. It downloads `method_and_weights.zip` from this repository and the public data, writes the CSV files, scores them with the official evaluator, and draws the tables and the figure. A GPU is optional (about 0.4 s per image on a GPU).

**Quick check for the jury (≈5 min, CPU only, small download).** Reproduces the final experimental result, F1 0.964 / 0.210 px, with the official evaluator:
```bash
git clone https://github.com/fznumber/reto-trustworthy-atoms.git && cd reto-trustworthy-atoms
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu   # CPU PyTorch; drop the extra index on a GPU machine
python -m atoms_challenge.cli download
python -m atoms_challenge.cli prepare --source data/raw/experimental_test_set.pkl --out data/prepared/experimental
python -m method --data data/prepared/experimental --split test --out outputs/experimental
python -m atoms_challenge.cli evaluate --data data/prepared/experimental --split test --predictions outputs/experimental/predictions_ours.csv --out outputs/rescored
```
`outputs/rescored/summary.json` then shows F1 0.964 and mean error 0.210 px. Checked from a fresh clone on Linux with Python 3.12 and CPU PyTorch: about 3 minutes for the 10 images. Positions differ from `submissions/predictions/` by at most 0.3 px (CPU instead of the GPU used for the final run); the scores are the same.

The repository has no unit-test suite: the check is the official evaluator, run on the frozen predictions as above.

**Command line, synthetic `ladder` data.** The `ladder` download is 1.05 GB. From the repository root, with Python 3.10 or newer:
```bash
pip install -r requirements.txt
python -m atoms_challenge.cli download --kind ladder --allow-large
python -m atoms_challenge.cli prepare --kind ladder --allow-large --source data/raw/simulated_SSIM_test_set.pkl --max-scenes 30 --out data/prepared/ladder-30
python -m method --data data/prepared/ladder-30 --split validation --out outputs/validation
python -m atoms_challenge.cli evaluate --data data/prepared/ladder-30 --split validation --predictions outputs/validation/predictions_ours.csv --out outputs/rescored
```

## What is in this repository
| Path | Content |
|---|---|
| `method/` | The method. `pipeline.py` holds `predict`; `network.py` AtomDuo; `evidence.py` the raw-image check; `signals.py`, `trees.py` and `confidence.py` the confidence; `report.py` the tables and the figure |
| `weights/` | The two AtomDuo networks (12 MB each) and the trained confidence (64 kB, plain NumPy arrays) |
| `method_and_weights.zip` | `method/` and `weights/` in one file, for the notebook |
| `submission.ipynb` | The whole entry, start to finish |
| `training/` | The exact scripts that trained the two networks, and the training chain step by step |
| `run_final.py` | The single final evaluation, as run on our cloud account (the bucket is read from `RESULTS_BUCKET`) |
| `final_results/` | The single final evaluation: tables, figures, official scorer outputs and `record.json` with the hash of every file used |
| `validation_results/` | Validation rehearsal: scores, noise levels, coverage, flags, what cleaning changed, confidence summary, erased-column test (`ERASED_COLUMNS.md`) |
| `figures/` | Figures used in the summary and the report |
| `submissions/` | Hackathon deliverables: summary, video script, final predictions |
| `annex/denoising_audit/` | Separate earlier line by a teammate, not part of the method: ResUNet/NAFNet denoisers and a per-image audit (notebook 01), with its own README |
| `annex/conformal_confidence/` | Separate line by a teammate, not part of the method: conformal risk control for the image confidence, with its own README |
| `SUMMARY.md`, `WRITEUP.md`, `VIDEO_SCRIPT.md` | Summary, full report, video script |

## Output files
| File | Content |
|---|---|
| `predictions_ours.csv` | Challenge format: `image_id,x,y,confidence,image_confidence`, every image included |
| `predictions_raw.csv`, `predictions_gaussian.csv` | The two official baselines, same finder |
| `atom_flags.csv` | Each atom with its evidence `z`, green or red, and whether it was correct |
| `table_*.csv`, `figure.png` | Scores, coverage, noise levels, what cleaning changed, flags, figure |

## Data and models we used
| Source | Use | License |
|---|---|---|
| [ParticleLocSeg](https://doi.org/10.5281/zenodo.10887716) `training` set | Training: the 6000 least noisy of 10 000 images | CC BY 4.0 |
| ParticleLocSeg `ladder` validation split | Choosing the method and training the confidence | CC BY 4.0 |
| ParticleLocSeg unlabelled real series (`in_situ`, `grain_boundary`, `particle_1`) | Measuring real noise; fine-tuning against repainting (`in_situ` frames 0–109, `grain_boundary` frames 0–15, no labels); `particle_1` only as a control | CC BY 4.0 |
| ParticleLocSeg `ladder` test split and 10 `experimental` images | Final evaluation | CC BY 4.0 |
| [Wei benchmark](https://doi.org/10.18126/E73H-3W6N) | Final evaluation | CC BY 4.0 |
| [BiFeO3 STEM image](https://zenodo.org/records/4555979) | Development test on another material | CC BY 4.0 |
| U-Net from the ParticleLocSeg authors and their fine-tuned AtomSegNet | Comparison only; not included | Weights: CC BY 4.0. The authors' code has no license, so we do not redistribute it |
| [Restormer](https://github.com/swz30/Restormer) code | Network architecture, unmodified, trained from scratch by us | MIT, copy in `method/third_party/` |
| BM3D Python package | Comparison only; **not part of the method** | Non-commercial use |
| [Challenge starter](https://github.com/DL4EM/michack3-trustworthy-atoms) | Finder and evaluator, unmodified, commit `cd3a286` | MIT |

We changed the format of the ParticleLocSeg data (pickle to NPZ, coordinate order) with the official starter, and added noise to it for training.

## References
Scientific literature behind the method and its evaluation. Metrics in these papers use their own datasets, tolerances and protocols, so they **must not be compared directly** with our numbers (the challenge fixes a 2-pixel tolerance and full-coverage evaluation).

**Challenge data and benchmarks**
- Eliasson, H. & Erni, R. (2024). Localization and segmentation of atomic columns in supported nanoparticles for fast scanning transmission electron microscopy. *npj Comput. Mater.* 10, 168. [doi:10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0). Data: [doi:10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716)
- Wei, J., Blaiszik, B., Scourtas, A., Morgan, D. & Voyles, P. M. (2023). Benchmark tests of atom segmentation deep learning models with a consistent dataset. *Microsc. Microanal.* 29(2), 552–562. [doi:10.1093/micmic/ozac043](https://doi.org/10.1093/micmic/ozac043). Data: [doi:10.18126/E73H-3W6N](https://doi.org/10.18126/E73H-3W6N)
- BiFeO3 STEM data. [zenodo.org/records/4555979](https://zenodo.org/records/4555979)

**HAADF physics and column quantification**
- Dwyer, C. (2021). Quantitative annular dark-field imaging in the scanning transmission electron microscope — a review. *J. Phys. Mater.* 4(4), 042006. [doi:10.1088/2515-7639/ac1ab8](https://doi.org/10.1088/2515-7639/ac1ab8) — why a spot is a projected column whose intensity depends on thickness and atomic number.
- De Backer, A., Van den Bos, K. H. W., Van den Broek, W., Sijbers, J. & Van Aert, S. (2016). StatSTEM: an efficient approach for accurate and precise model-based quantification of atomic resolution electron microscopy images. *Ultramicroscopy* 171, 104–116. [doi:10.1016/j.ultramic.2016.08.018](https://doi.org/10.1016/j.ultramic.2016.08.018) — basis of our Cramér–Rao estimate.
- Nord, M. et al. (2017). Atomap: automated analysis of atomic resolution images using two-dimensional Gaussian fitting. *Adv. Struct. Chem. Imaging* 3, 9. [doi:10.1186/s40679-017-0042-5](https://doi.org/10.1186/s40679-017-0042-5)
- Mukherjee, D., Miao, L., Stone, G. & Alem, N. (2020). mpfit: a robust method for fitting atomic resolution images with multiple Gaussian peaks. *Adv. Struct. Chem. Imaging* 6, 1. [doi:10.1186/s40679-020-0068-y](https://doi.org/10.1186/s40679-020-0068-y)
- Zhao, Z. et al. (2025). STEMax_PF: accurate and fast peak-finding for atom quantitative analysis. *Microstructures* 5, 20250100. [doi:10.20517/microstructures.2025.29](https://doi.org/10.20517/microstructures.2025.29)
- Han, J. et al. (2022). Materials property mapping from atomic scale imaging via machine learning based sub-pixel processing. *npj Comput. Mater.* 8, 196. [doi:10.1038/s41524-022-00880-x](https://doi.org/10.1038/s41524-022-00880-x)

**Denoising and its failure modes**
- Zamir, S. W. et al. (2022). Restormer: efficient transformer for high-resolution image restoration. [arXiv:2111.09881](https://arxiv.org/abs/2111.09881) — the architecture of both AtomDuo networks.
- Chen, L. et al. (2022). Simple baselines for image restoration (NAFNet). [arXiv:2204.04676](https://arxiv.org/abs/2204.04676)
- Mevenkamp, N. et al. (2015). Poisson noise removal from high-resolution STEM images based on periodic block matching. *Adv. Struct. Chem. Imaging* 1, 3. [doi:10.1186/s40679-015-0004-8](https://doi.org/10.1186/s40679-015-0004-8)
- Lobato, I., Friedrich, T. & Van Aert, S. (2024). Deep convolutional neural networks to restore single-shot electron microscopy images. *npj Comput. Mater.* 10, 10. [doi:10.1038/s41524-023-01188-0](https://doi.org/10.1038/s41524-023-01188-0)
- Wang, F., Henninen, T. R., Keller, D. & Erni, R. (2020). Noise2Atom: unsupervised denoising for scanning transmission electron microscopy images. *Appl. Microsc.* 50, 23. [doi:10.1186/s42649-020-00041-8](https://doi.org/10.1186/s42649-020-00041-8) — documents false atoms drawn by a denoiser, the failure our checks target.
- Lee, S. et al. (2026). AI-assisted atomic-scale analysis in STEM images. *J. Anal. Sci. Technol.* 17, 35. [doi:10.1186/s40543-026-00558-9](https://doi.org/10.1186/s40543-026-00558-9)

**Detection with deep learning**
- Lin, R., Zhang, R., Wang, C., Yang, X.-Q. & Xin, H. L. (2021). TEMImageNet training library and AtomSegNet deep-learning models for high-precision atom segmentation, localization, denoising, and deblurring of atomic-resolution images. *Sci. Rep.* 11, 5386. [doi:10.1038/s41598-021-84499-w](https://doi.org/10.1038/s41598-021-84499-w)
- Lin, Y. et al. (2023). A multiscale deep-learning model for atom identification from low-signal-to-noise-ratio transmission electron microscopy images. *Small Sci.* 3(8), 2300031. [doi:10.1002/smsc.202300031](https://doi.org/10.1002/smsc.202300031)

**Matching**
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. *Nav. Res. Logist. Q.* 2(1–2), 83–97. [doi:10.1002/nav.3800020109](https://doi.org/10.1002/nav.3800020109)
- Munkres, J. (1957). Algorithms for the assignment and transportation problems. *J. Soc. Ind. Appl. Math.* 5(1), 32–38. [doi:10.1137/0105003](https://doi.org/10.1137/0105003)

**Confidence, calibration and uncertainty**
- Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*. [doi:10.48550/arXiv.1706.04599](https://doi.org/10.48550/arXiv.1706.04599) — why a raw score is not a probability.
- Angelopoulos, A. N. & Bates, S. (2023). Conformal prediction: a gentle introduction. *Found. Trends Mach. Learn.* 16(4–5), 494–591. [doi:10.1561/2200000101](https://doi.org/10.1561/2200000101) — basis of `annex/conformal_confidence/`.
- Nomura, Y., Anada, S. & Kobayashi, S. (2024). Bayesian inference of atomic column positions in scanning transmission electron microscopy images. *Microscopy* 73, 481–487. [doi:10.1093/jmicro/dfae025](https://doi.org/10.1093/jmicro/dfae025)
- Guo, Y. et al. (2021). Defect detection in atomic-resolution images via unsupervised learning with translational invariance. *npj Comput. Mater.* 7, 180. [doi:10.1038/s41524-021-00642-1](https://doi.org/10.1038/s41524-021-00642-1) — one-class SVM and Patterson function, basis of the audit in `annex/denoising_audit/`.

**Texture and synthetic data**
- Plotnick, R. E. et al. (1996). Lacunarity analysis: a general technique for the analysis of spatial patterns. *Phys. Rev. E* 53(5), 5461–5468. [doi:10.1103/PhysRevE.53.5461](https://doi.org/10.1103/PhysRevE.53.5461)
- Rangel DaCosta, L., Sytwu, K., Groschner, C. & Scott, M. C. (2024). A robust synthetic data generation framework for machine learning in high-resolution transmission electron microscopy (HRTEM). *npj Comput. Mater.* 10, 165. [doi:10.1038/s41524-024-01336-0](https://doi.org/10.1038/s41524-024-01336-0)

## License
Our code and trained weights: [MIT](LICENSE). The sources in the table keep their own licenses.

## Team
Diego Hernan Loza Fernandez, Félix Ugarte Cejas, José Omar Arzabe Maure, José Luis Fernández Miranda, Laura Andrea Nina Peñaloza, Nancy Ninoska Tapias Pozo, Oscar Contreras Carrasco, Sergio Cespedes Montaño. Affiliations: TBD.

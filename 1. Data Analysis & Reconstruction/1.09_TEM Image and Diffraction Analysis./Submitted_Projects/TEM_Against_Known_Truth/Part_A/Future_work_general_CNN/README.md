# Future work: one CTF model for any microscope

> **Not part of the hackathon submission.** `predictions.csv` uses the challenge-only model
> (`../HPC/models/resnet18_full.pt`, notebook `../Part_A_2_HPC_CNN.ipynb`). This folder is a first step beyond the
> challenge.

The challenge-only CNN knows one microscope: 200 kV, Cs 1.2 mm, 0.893 Å/px, gold on carbon. Real users have other
microscopes. This work trains **one network for any uncorrected TEM**, aimed at a small tool that takes an image and
its microscope settings and returns defocus and astigmatism.

**What changes from the challenge model**
- **Random microscopes in training:** 60–300 kV, Cs 0.5–3 mm, pixel 0.54–1.79 Å, under- and overfocus, astigmatism up
  to about 80 nm (at 200 kV), dose 5–5000 e⁻/px, and camera blur.
- **Several specimens:** 76 specimen areas exported from TEM-view (`specimen_maps_general.npz`, gold on carbon, Si/SiO₂,
  CsPbBr₃, biological in ice), split into training, validation and test areas. MAPbBr₃ and a 1.56 Å pixel size are
  never trained on.
- **Universal units:** the network works in Scherzer units (Δf / √(Csλ), k (Csλ³)^¼), so one Thon ring means the
  same to it on any microscope.
- **Training:** early stopping with learning-rate drops, and optional Optuna hyperparameter tuning (`tune`, then
  `train --from-study`).
- **Testing:** a fixed 1000-image general test set built from a seed on new specimen areas:
  - 200 images on the challenge microscope;
  - 600 on random microscopes in four defocus regimes;
  - 100 at an unseen pixel size;
  - 100 of an unseen specimen.

**First results (HPC run 2, [`general_CNN_results.ipynb`](general_CNN_results.ipynb))**

| test images | general model | challenge-only model |
| --- | --- | --- |
| gold on carbon, random microscopes (528) | 87.8 | – |
| all off the challenge microscope (800) | 76.8 | 0.9 |
| challenge microscope, new specimen areas (200) | 95.6 | 94.5 |
| our original 200-image challenge test set | 96.3 | 99.4 |

One network now works across microscopes, and on new areas of the challenge specimen it beats the challenge-only
model. Its weak points are specimens other than gold on carbon (about 51; 39 for the unseen MAPbBr₃) and very low
doses. **Next steps:** many more non-gold specimen areas, sampled in balance; Optuna tuning on several GPUs; then
the toolkit.

| file | what it is |
| --- | --- |
| `gpu_ctf_images_general.py` | GPU image generator for any microscope and specimen area (`export`, `verify` against TEM-view at 80/200/300 kV, `benchmark`, `show`) |
| `train_ctf_cnn_general.py` | training, tuning and testing (`train`, `tune`, `test`), with a SLURM example in its header |
| `specimen_maps_general.npz` | the 76 exported specimen areas (18 MB) |
| `general_CNN_results.ipynb` | analysis of HPC run 2 |
| `results/` | the run's small outputs: training history, test report and predictions, and the test set's `cases.csv` and `TRUTH.csv` |

The trained model (`general_r18.pt`, 61 MB) and the test images (130 MB) are on the team's shared Google Drive
(`Part A/HPC/run_2_results/models.zip`). The notebook unpacks them once into `hpc_results/run_2/` next to the
repository.

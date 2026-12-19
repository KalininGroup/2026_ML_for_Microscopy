# Part A: defocus and astigmatism (CTF)

The task: estimate the defocus, two-fold astigmatism and astigmatism angle of 60 simulated TEM images of gold on
carbon (200 kV, Cs 1.2 mm, 0.893 Å/px, 224 × 224 px; 50, 200 and 1000 e⁻/px and noise-free). The score per case is
100 · g(Δdefocus, 5 nm) · g(ΔA1, 3 nm) · [angle term].

**Read the notebooks in this order:**

| notebook | what it covers |
| --- | --- |
| [`Part_A_1_local_CNN.ipynb`](Part_A_1_local_CNN.ipynb) | our 200-image test set; TEM-view's reference fitter (88.4) and why it loses points; the 10,000-image training set; a CNN trained on a laptop (91.3) |
| [`Part_A_2_HPC_CNN.ipynb`](Part_A_2_HPC_CNN.ipynb) | the HPC-trained ResNet-18 (99.4); physics refinement tested and rejected; CTF correction against the true specimen; **the final 60 predictions** |
| [`Part_A_physics_fitter.ipynb`](Part_A_physics_fitter.ipynb) | Mridul Shrestha's physics-based fitter: adds the missing phase offset and a global search (95.8 against the reference's 88.1 on its benchmark) |

**Code and data**

| path | what it is |
| --- | --- |
| `HPC/gpu_ctf_images.py` | TEM-view's image formation repeated in PyTorch on the GPU, from the exported exit wave (matches TEM-view exactly) |
| `HPC/train_ctf_cnn.py` | HPC training script: images generated as it trains, none stored |
| `HPC/exit_wave_au_20nm.npz` | the exit wave and microscope settings exported from TEM-view (the only data file the HPC needs) |
| `HPC/models/resnet18_full.pt` | **the submitted model**, plus `resnet18_full_history.csv` |
| `models/cnn_v1.pt` | the local CNN from notebook 1, plus its history |
| `ctf_tools.py` | loading cases, showing an image with its Thon rings, running TEM-view's fitter, scoring |
| `ctf_pipeline.py` | loading any of our models, and the physics refinement |
| `predict_part_a.py` | writes the team's `../predictions.csv`: the 60 Part A rows, merged with Part B's `../Part_B/predictions_partB.csv`; and `part_a_info.json` |
| `ctf_test_set/` | the 200 test images (`ctf/`), `cases.csv`, `TRUTH.csv`, and saved predictions of each method |
| `figures/` | the summary figure used in the repository README |
| `Future_work_general_CNN/` | **future work, not part of the submission**: one CNN for any uncorrected microscope |

The 10,000-image training set (1 GB) is on the team's shared Google Drive (`Part A/ctf_training_set`), not in git.
Notebook 1 finds it there automatically. Without it, the notebook skips only the validation plots.

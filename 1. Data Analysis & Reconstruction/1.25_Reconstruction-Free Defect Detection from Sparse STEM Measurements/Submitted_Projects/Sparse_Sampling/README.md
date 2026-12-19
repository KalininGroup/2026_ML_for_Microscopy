# Reconstruction-free defect detection from sparse STEM images

Syed Muhammad Shabbir Madad Naqvi, Sungkyunkwan University (SKKU)

Lattice-guided detection of atomic defects in WSe2. ML for Microscopy Hackathon 3, challenge 1.25.

## Idea

Measure four corners and five small guide patches, work out the crystal lattice, predict every Se and W site, and measure only those sites. We skip the hollow centres and never reconstruct the image.

## Result (16 hidden test images, 2,406 defects)

| Method | Pixels measured | Precision | Recall | F1 |
|---|---|---|---|---|
| Reconstruct then detect, random pixels | 20% | 0.78 | 0.77 | 0.78 |
| Direct U-Net, random pixels | 20% | 0.86 | 0.78 | 0.82 |
| Lattice + U-Net | 6.5% | 0.81 | 0.85 | 0.83 |
| Lattice + physics rule | 8.3% | 0.89 | 0.89 | 0.89 |
| Lattice + U-Net | 8.3% | 0.90 | 0.95 | 0.92 |

Lowest tested sampling with precision and recall both at least 0.80: 6.5% (lattice U-Net), 8.3% (physics rule), 50% (random pixels; direct detection at 20% just missed).

![F1 against pixels measured](hackathon125/final_test.png)

![Found, missed and false alarms](hackathon125/success_and_failure.png)

## Speed

| Step (CPU, no GPU) | Time per image |
|---|---|
| Lattice fit, first version (used for the hidden test) | 6.4 s |
| Lattice fit, fast version | 0.11 s (slowest 0.88 s) |
| Physics rule | 0.07 s |
| **Total, fast fit + physics rule** | **0.17 s** |
| **Total, fast fit + U-Net** | **10.2 s** |

The fast version calculates the lattice directly instead of searching for it. On the 91 training and validation images it gave no wrong lattices, and both detectors kept the same validation F1: 0.87 for the physics rule and 0.92 for the U-Net.

## Files

- `challenge125_final.ipynb`: the complete notebook, with outputs
- `fast_lattice_check.ipynb`: the fast lattice fit, with its speed and accuracy check
- `fast_unet_check.ipynb`: the same check with the U-Net
- `hackathon125/`: trained models, data split, scores and figures
- `challenge125_summary.pdf`: the 2-page project summary

## Run it

**On your own computer**

1. Keep the `hackathon125` folder next to the notebook.
2. `pip install torch numpy scipy matplotlib pillow huggingface_hub jupyter`
3. Open `challenge125_final.ipynb` and run all cells. The data downloads by itself.

**On Google Colab**

1. Copy the `hackathon125` folder to the top level of your Google Drive ("My Drive").
2. Upload the notebook to Colab, choose Runtime > Run all, and allow access to Drive.

With the saved models, a CPU is enough (about an hour or more). Without them, a GPU is needed and training takes about 2 hours.

## How the test was kept fair

- Images were split by whole image: 75 training, 16 validation, 16 test. A check for shared defect patterns found no overlapping images, though it can miss small overlaps.
- The two random-pixel methods use the same observed pixels, with 3 different masks per test image.
- All thresholds were fixed on training or validation images before the test.
- A detection counts if it is within 8 px of a labelled defect (half a lattice spacing). Each defect counts once.

## Limits

- The microscope is simulated: pixels are revealed from complete images.
- The hidden-test scores and times use the first version of the lattice fit (6.4 s per image). We checked the faster version on training and validation images.
- The method needs a regular crystal lattice.
- The reconstruction baseline is Gaussian interpolation, not FSHNet.

## Data and related work

- EMSeek dataset, WSe2 atomic defects, CC BY 4.0. Chen, G., Yuan, W., & You, F. (2025), "Bridging Electron Microscopy and Materials Analysis with an Autonomous Agentic Platform". https://doi.org/10.5281/zenodo.18340509
- Atomic lock-on, which infers a lattice from a sparse scan to place the beam on a chosen atom: Roccapriore, K. M., Ross, F. M., & Klein, J. https://arxiv.org/abs/2506.23255

## AI disclosure

Claude (Anthropic) wrote the code and drafted the text. The corner-lattice idea, the choice of Se and W sites, and the visual checks of the atom positions are the author's.

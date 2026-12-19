# Basement Membrane Segmentation and Quantification

Give it an electron micrograph of lung tissue. It finds the basement membrane, then measures its thickness, gaps and irregularities.

![From image to measurements](images/pipeline.gif)

**Team Sorby.exe (Team 3), Challenge 1.11, ML for Microscopy Hackathon 2026**

| Summary (PDF) | Video |
|---|---|
| [Read the summary](docs/summary.pdf) | [Watch on YouTube](https://www.youtube.com/watch?v=z3mS2kASDW4) |

## Try it

You need [uv](https://docs.astral.sh/uv/). The trained model and two example images are included: 44 is one of the test images, and 21 has no expert mask. A GPU is faster but not required.

```bash
git clone https://github.com/Dharun235/mic-hackathon-team3-basement-membrane.git
cd mic-hackathon-team3-basement-membrane
uv run python run.py examples --out my_results
```

**Input:** TEM images as `.nxs` files (the dataset's format), or a folder of them. The pixel size is read from each file. In a folder, images that already have an expert mask are skipped.

**Output:**

| File | What is in it |
|---|---|
| `overview.json` | The main numbers for all images together |
| `summary.csv` | One row per image: membrane length, thickness, gaps, waviness, bulges, branch points |
| `masks/`, `overlays/` | The membrane as a mask, and drawn in red on the image |
| `thickness_quality.csv` | Thickness in nm at each measured position |
| `gaps.csv`, `stretches.csv` | Each candidate gap, and the shape of each 1 µm stretch |
| `patterns/` | Groups of similar stretches, and unusual ones. Needs at least 30 stretches |

## How it works

1. **Find the membrane.** We started from a network trained on kidney basement membrane ([FPW-DL](https://github.com/najafian-lab/fpw-dl-v1)) and trained it further on lung images. It marks every pixel that it takes for membrane. The result is called a mask.
2. **Measure thickness.** The mask shows where to look. The width is measured between the two edges in the grey values of the image.
3. **Find gaps and irregularities.** The centre line of the mask is followed to find breaks, waviness, bulges and branches.
4. **Group patterns.** Similar 1 µm stretches of membrane are grouped, and unusual ones are flagged.

Only step 1 is trained. Steps 2 to 4 are fixed calculations.

## Which data we used for what

The [challenge dataset](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ) has 46 TEM images and 7 SBF-SEM slices. Experts marked the membrane by hand in 9 of the TEM images and 1 of the slices. It has no train and test split, so we made this one:

| Used for | Images | Expert mask |
|---|---|---|
| **Training** | 6 TEM: 05, 11, 17, 26, 28, 39 | Yes, used to teach the model |
| **Testing** | 3 TEM: 38, 44, 46 | Yes, used to score the model, never to train it |
| **Measuring** | The other 37 TEM | No. The model made these masks |
| **Extra test** | 1 SBF-SEM slice: 0031 | Yes. The model found none of the membrane |
| Not used | The other 6 SBF-SEM slices | No |

A number such as 05 means the file `Os80_IIb_05.nxs`.

- **No shared tissue.** 05, 11 and 17 show the same tissue at different zooms, so all three are in training. We found no tissue that appears in both training and test images.
- **No hidden hints.** In the annotated files (`*_Basal*.nxs`), the expert's marking is also visible in the image itself. We take only the mask from them, and the image from the clean file.

## Results

All result files are in [results/](results).

### How well it finds the membrane

Scores on the 3 test images, compared with the expert masks:

| Image | Dice | IoU | clDice | Membrane found | Marks that are right |
|---|---|---|---|---|---|
| 38 | 0.478 | 0.314 | 0.593 | 98% | 43% |
| 44 | 0.766 | 0.620 | 0.911 | 91% | 91% |
| 46 | 0.691 | 0.528 | 0.809 | 88% | 75% |
| **Mean** | **0.645** | **0.488** | **0.771** | **93%** | **69%** |

Dice and IoU compare the areas, and clDice compares the centre lines (1 is perfect). "Membrane found" is the share of the expert's line that the model marked. "Marks that are right" is the share of the model's line that the expert also marked.

![Model in red, expert in green](images/test.jpg)

*Red: model. Green: outline of the expert mask.*

### What it measured

On the 37 TEM images without an expert mask. Four of them (01, 10, 32, 33) are too zoomed out to be reliable, so these totals cover 33:

| Measure | Result |
|---|---|
| Membrane measured | 967 µm |
| Typical thickness | 78 nm (the middle half is 39 to 118 nm) |
| Candidate gaps | 87 (0.09 per µm) |
| Groups of similar stretches | 5, and 54 unusual stretches |

The two largest groups are straight stretches: thinner ones (group 0: about 58 nm, 398 stretches) and thicker ones (group 1: about 109 nm, 465). The smaller groups have bulges (group 3: 76) or many branches (group 4: 114). The groups overlap a lot (silhouette score 0.33, where 1 is fully separate), and whether they mean something biologically has not been checked.

The "very wavy" group (group 2: 16) is partly a tracing artefact and not a finding. Five of its stretches are only a few pixels long, and in others the traced line turns back on itself at a branch although the membrane is straight.

Example pictures of each group, with the stretch outlined in yellow, are in [results/patterns/examples/](results/patterns/examples).

### Limits

- **Few test images.** There are only 3. We also used them once to choose between two trained models: adding expert corrections of 3 more images (24, 25, 42) to the training did not help (Dice 0.625 instead of 0.645), so we kept the first model.
- **Wrong marks.** The model sometimes marks collagen or cell outlines as membrane, and this affects the measurements too. Our microscopist's rules for telling them apart are in [labels/NOTES_basement_membrane.md](labels/NOTES_basement_membrane.md).
- **Gaps are candidates.** A gap can be membrane that was missed. Our microscopist checked the 22 gaps found in the organisers' own masks: 11 were real breaks, 4 were membrane that had not been drawn, and 7 were unclear ([labels/gap_labels.csv](labels/gap_labels.csv)).
- **Thickness may be too low.** Our 78 nm is below [published averages for human lung](docs/valency.md#2-checking-the-thickness), and we do not know why yet.
- **Repeated tissue.** Some of the 33 images show the same tissue, so part of the membrane is counted more than once. Images 15 and 18 also show tissue from training images.
- **TEM only.** It does not work on SBF-SEM yet.

## How we used Valency's Bond

We searched the literature with [Valency](https://valency.io)'s Bond (MCP) through Claude Code. It shaped the project in three ways:

- **It led us to our model.** Bond found methods for kidney membrane but none for lung. One of those papers pointed us to FPW-DL, the kidney network we built on. Trained on the same 6 images, it found 93% of the membrane, and a standard U-Net found 53%.
- **It gave us a check on thickness.** Published averages for human lung are 121 to 164 nm, higher than our 78 nm. We would not have known this otherwise.
- **It showed that gaps can be normal.** Healthy human lung has natural gaps in this membrane, so a gap is not automatically damage.

The full story, with the papers and what is still untested: [docs/valency.md](docs/valency.md).

## Train it yourself

Training needs an NVIDIA GPU. It took about 40 minutes on a free Kaggle T4.

```bash
# 1. Download the full dataset (about 760 MB) and the kidney weights
uv run python scripts/download_data.py
curl -L -o models/kidney/weights.h5 https://raw.githubusercontent.com/najafian-lab/fpw-dl-v1/main/model/weights.h5

# 2. Train on the 6 training images. Saves outputs/model.pt
uv run python src/train.py

# 3. Score it on the 3 test images
uv run python src/predict.py --model outputs/model.pt --out-dir outputs/test

# 4. Measure the 37 images without an expert mask
uv run python run.py data/raw/TEM_nxs_files --model outputs/model.pt --out outputs/measured
```

The split is set by `TRAIN` and `TEST` in [src/train.py](src/train.py).

## Contributors

| | Part |
|---|---|
| **Dharunkumar Senthilkumar** ([@Dharun235](https://github.com/Dharun235)) | Finding the membrane: detection and segmentation |
| **Karol Murgrabia** ([@karolus876](https://github.com/karolus876)) | Thickness |
| **Vismayashhree (Dr Dhanashree)** ([@VismayaShhree](https://github.com/VismayaShhree)) | Gaps, irregularities and patterns, and expert checks |

## Credits

- **Data:** [lung electron micrographs](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ) by Sara Timm (Charité) and Christoph Koch (Humboldt University of Berlin), CC BY 4.0. The pictures in `images/` and `results/` are these images with our results drawn on them.
- **Model:** [FPW-DL](https://github.com/najafian-lab/fpw-dl-v1) network and kidney weights, Najafian Lab, MIT.
- **Training code:** partly adapted from [MembraneAI](https://github.com/roanenicki/membraneai-mic-hackathon3), roanenicki, MIT. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
- **Literature search:** [Valency](https://valency.io)'s Bond. See [how we used it](docs/valency.md).
- **Code** was written with Claude Code. The expert masks came with the dataset. Biological judgements were made by the microscopist on our team.

# Unlabeled: segmentation quality without ground truth

Machine Learning for Microscopy Hackathon, challenge 1.8: Segmentation Quality
Assessment Without Ground Truth (Rosalind Franklin Institute).
Team: Asif Hossain, Shafin Mahmud, Debora Ferrari, Peter Chundama Daka.

| | |
|---|---|
| **Project presentation (video)** | [youtube.com/watch?v=KKxuNpep3aM](https://www.youtube.com/watch?v=KKxuNpep3aM) |
| **Project description** (2 pages, IEEE format) | [docs/PROJECT_DESCRIPTION.pdf](docs/PROJECT_DESCRIPTION.pdf) |
| **How the method developed** | [docs/ITERATIONS_AND_DECISIONS.pdf](docs/ITERATIONS_AND_DECISIONS.pdf) |
| **How we used Valency** | [docs/valency.md](docs/valency.md) |
| **The hand-in files** | [results/](results/) ([what each file is](results/README.txt)) |

## Contents

1. [The challenge](#1-the-challenge)
2. [The datasets](#2-the-datasets)
3. [Results at a glance](#3-results-at-a-glance)
4. [Documents and presentation](#4-documents-and-presentation)
5. [How to run the project](#5-how-to-run-the-project)
6. [Where to find each result](#6-where-to-find-each-result)
7. [How it works](#7-how-it-works)
8. [Tests behind the numbers](#8-tests-behind-the-numbers)
9. [Spatial error maps](#9-spatial-error-maps)
10. [Review strategy](#10-review-strategy)
11. [Versions compared](#11-versions-compared)
12. [Limitations](#12-limitations)
13. [Use of Valency](#13-use-of-valency)
14. [Code guide](#14-code-guide)

## 1. The challenge

Deep-learning models segment microscopy images quickly, but checking every
segmentation by hand is slow, and on new data there is no ground truth to check
against. The challenge: given several candidate segmentations of the same image
or volume (a *region of interest*, ROI), **rank them from best to worst without
seeing the correct answer**. It also asks for spatial maps of likely errors and a
strategy for deciding what an expert should review first.

Unlabeled does this with one program for all three datasets:

- **In 3D**, each candidate is judged on its own shape. Candidates are never
  overlaid, merged or voted on: the organisers pointed out that combining degraded
  copies would recover the ground truth.
- **For the lamellae**, the model also compares each label with the other three
  labels of its image through summary numbers such as their Dice with each other.
  Labels are never merged or voted on.

## 2. The datasets

| Dataset | Imaging | ROIs | Candidates per ROI | With ground truth | Zenodo |
|---|---|---|---|---|---|
| Vesicles | 3D cryo-electron tomography | 47 tomograms | 8 | 5 (CryoET008, 020, 024, 030, 042) | 24830753 |
| Placenta | 3D synchrotron X-ray CT | 20 volumes | 10 | 2 (WL011, WL019) | 24831145 |
| Lamellae | 2D cryo-FIB SEM | 169 images of 61 lamellae | 4 (labels sem-A to sem-D) | 169 (which label was proofread, `key.csv`) | 24786597 |

What we learned from the data, and how it shaped the method:

- **Very few labelled 3D volumes.** Only 7 of 67 volumes have ground truth, so the
  evidence is 5 volumes for the vesicles and 2 for the placenta, not 40 or 20
  candidates. All 3D numbers are reported per held-out volume.
- **The placenta ground truths are not typical.** They are about 85% tissue, while
  most other placenta volumes are much sparser. The simulated training examples
  therefore also include inverted ground truth and random tissue-like patterns.
- **Candidates of one ROI are often very close.** In CryoET042 the top four
  candidates are within 0.02 Dice of each other, so a perfect order is hard to get.
- **The lamella labels are close too.** In 12 of the 13 images the model answers
  wrongly, the label it picks still has a Dice of at least 0.95 with the proofread one.
- **Label A is the proofread label in 35% of the images**, so "always label A" is
  a baseline to beat, as well as guessing (25%).
- **Files are used exactly as downloaded.** A compressed copy gave different
  lamella numbers, so nothing is converted. The team's separate preprocessing code
  read every vesicle and lamella file independently and found identical file lists
  and contents.

## 3. Results at a glance

Every number comes from volumes or images the model never saw in training
(3D: one volume left out at a time; lamellae: whole lamellae held out in ten
folds). Spearman: 1 = perfect order, 0 = random order.

![How well Unlabeled ranks, tested only on data it never trained on](docs/figures/1_results.png)

| Dataset | Measure | Result | Baseline |
|---|---|---|---|
| Vesicles (5 volumes with ground truth) | Spearman with true Dice | **0.90** (nested 0.89) | volume alone 0.15 |
| Placenta (2 volumes with ground truth) | Spearman with true Dice | **0.88** (nested 0.87) | volume alone 0.74 |
| Lamellae (169 images, 61 lamellae) | Proofread label found | **92.3%** (95% CI 84-98%) | guessing 25%; always label A 35%; shuffled answers 23.9% |

- In four of the five vesicle volumes the Spearman is 0.93 or higher (0.93, 0.93,
  0.95, 0.98); the fifth, CryoET042, is 0.69.
- In three of the seven 3D volumes the top-ranked candidate is the true best, and
  the top pick never loses more than 0.018 Dice (a random pick loses 0.04 to 0.06).
- Retrained on shuffled answers, every model falls to chance.

The 3D scores are **relative**: they order candidates within a ROI but cannot say
on their own whether a candidate is good (a 3D quality alarm was built and failed
its test). See [Tests behind the numbers](#8-tests-behind-the-numbers) and
[Limitations](#12-limitations).

**What the challenge asks for, and where it is:**

| Expected output | Where |
|---|---|
| Ranking of all predictions for each tomogram/image | `results/vesicles/ranking_CryoET_all.csv`, `results/placenta/ranking_WL_all.csv`, `results/lamellae/ranking_lamellae_all.csv` |
| Quality assessment without ground truth | `results/*/scores_*.csv`; lamellae: `results/lamellae/proofread_answers.csv` (probabilities) and `quality_alarm.csv` (estimated Dice) |
| Spatial maps of potentially incorrect regions | `results/maps/` (see [Spatial error maps](#9-spatial-error-maps)) |
| Strategy for prioritising expert review | `results/review_priority.csv` (see [Review strategy](#10-review-strategy)) |

## 4. Documents and presentation

| Document | Content |
|---|---|
| [Presentation video](https://www.youtube.com/watch?v=KKxuNpep3aM) | The project in a short talk |
| [docs/PROJECT_DESCRIPTION.pdf](docs/PROJECT_DESCRIPTION.pdf) | Two-page project description in IEEE conference format, references on page 3 |
| [docs/ITERATIONS_AND_DECISIONS.pdf](docs/ITERATIONS_AND_DECISIONS.pdf) | How the method developed, what was tried and why it was kept or dropped |
| [docs/valency.md](docs/valency.md) | How the Valency literature search shaped the method and the write-up |
| [docs/figures/](docs/figures/) | The result figures used in this README (made by `python scripts/make_figures.py`) |

## 5. How to run the project

All commands are run from the repository folder (the folder with `main.py`).

### 5.1 Install

```bash
pip install -r requirements.txt          # Python 3.14; package versions of the frozen run
```

On Windows, use `py -3 main.py ...` if `python` is not found.

### 5.2 Put the dataset in place

The raw data is not in git. Download the three datasets from Zenodo
(vesicles 24830753, placenta 24831145, lamellae 24786597), unzip them, and put
them in `data/raw/` so the folders look like this:

```
data/raw/
  CryoET_Synaptic_Vesicle/        vesicles
    image/                          CryoET001.tiff ... CryoET047.tiff
    segmentations/                  CryoET001_pred_002.tif ... (8 per volume)
    sample_groundtruth/             CryoET008_gt.tiff ... (5 volumes)
  synchrotron CT/                 placenta
    image/                          WL001.tif ... WL020.tif
    segmentations/                  WL001_pred_012.tif ... (10 per volume)
    sample_groundtruth/             WL011_gt.tif, WL019_gt.tif
  2D cryogenic plasma/            lamellae
    data.csv                        one row per image: image + 4 label paths
    labels.csv
    key.csv                         which label was proofread (needed only to train)
    batch_01/ ... batch_07/adaptive_polish/sem-A/, sem-A_labels/, ... sem-D_labels/
```

The three top folder names may differ (sub-folders are searched), but keep the
inside layout. Do not rename, convert or compress any file. Do not use Zenodo
record 21804785: the organisers' rules forbid it. Full notes:
[data/raw/README.txt](data/raw/README.txt).

### 5.3 Run

```bash
python main.py rank        # rank every dataset found in data/raw
python main.py check       # re-read every ranking CSV: must print PASS
```

Every command, in the order you would normally run them:

| Command | What it does | Output goes to |
|---|---|---|
| `python main.py rank` | Ranks every dataset found in `data/raw` (the submission) | `results/vesicles/`, `results/placenta/`, `results/lamellae/` |
| `python main.py check` | Re-reads every ranking CSV before hand-in (every candidate exactly once, each ROI complete and in one block) | prints PASS or FAIL per dataset |
| `python main.py evaluate` | True Dice and object F1 of the volumes with ground truth | `results/evaluation/` |
| `python main.py validate` | All validation tests (run `evaluate` first) | `results/validation/` (`report.txt`, per-volume tables, alarm tables, risk-coverage figure) |
| `python main.py maps` | Spatial maps of likely errors and the review priority list (run after `rank`) | `results/maps/`, `results/review_priority.csv` |
| `python main.py look` | Middle slices with candidate outlines, for a quick visual check | `results/look/` (not in git) |
| `python main.py train` | Rebuilds the 3D training tables (about 25 min; not needed to rank) | `data/training/` |

Options: `--only vesicles|placenta|lamellae` (one dataset), `-o OUTPUT_FOLDER`
(another output folder), `-j JOBS` (parallel jobs), `--device auto|cpu|cuda`.

Other scripts:

| Script | What it does |
|---|---|
| `python scripts/make_figures.py` | Remakes the figures in `docs/figures/` from `results/` |
| `python scripts/realism_check.py` | Tests whether the simulated placenta examples look like real candidates (prints the AUCs) |
| `python tests/test_smoke.py` | Quick tests: shape measures, Dice, scoring from the training tables |
| `python tests/test_commands.py` | Tests of the metrics, file finding, `check` and the maps |

**The first run is slow** because every mask is measured; the measurements are
saved in `data/cache/` (not in git) and reused, so later runs take seconds to
minutes. A measurement is redone only when the code that reads or measures masks
changes (`preprocessing/`, `features.py`, `placement.py`), a setting it depends on
changes, the input file changes (size or modification time), or the cache is
deleted. The lamella measurements are reused only if the measuring code and
every image and label file (size and modification time) are unchanged. If in
doubt, delete `data/cache/` before running; it is rebuilt automatically. CPU and
GPU give the same numbers.

### 5.4 GPU (optional)

The slow 3D filters can run on an NVIDIA GPU with CuPy:

```bash
pip install cupy-cuda13x     # CUDA 13 (cupy-cuda12x for CUDA 12; must match the toolkit)
export CUDA_PATH='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2'   # if CuPy cannot find it
```

`--device auto` (default) uses the GPU when available, else the CPU; the first
line printed says which. A file that does not fit in GPU memory is redone on the
CPU. With a GPU, `-j 1` or `-j 2` is best. Training and the lamellae part always
run on the CPU.

## 6. Where to find each result

The `results/` folder in git holds the output of the frozen run. Every folder in
it has a `README.txt` that explains its files and lists the warnings of its run.

```
results/
  README.txt                          list of the hand-in files
  review_priority.csv                 what an expert should check, in order (all datasets)
  vesicles/                           ranking_CryoET_all.csv (submission), scores_CryoET.csv
  placenta/                           ranking_WL_all.csv (submission), scores_WL.csv
  lamellae/                           ranking_lamellae_all.csv (submission), proofread_answers.csv,
                                      quality_alarm.csv, review_list_lamellae.csv, proofread_report.txt
  evaluation/                         true Dice and object F1 of the volumes with ground truth
  validation/                         report.txt (all validation numbers), per_roi_*.csv, alarm_*.csv,
                                      risk_coverage.png
  maps/                               error maps of every top pick, regions_*.csv, maps_report.txt
```

| I want to see... | File |
|---|---|
| The ranking of one dataset | `results/<dataset>/ranking_*_all.csv` (one column `file`, best first within each ROI) |
| The score of every candidate | `results/vesicles/scores_CryoET.csv`, `results/placenta/scores_WL.csv` |
| How sure the lamella model is | `results/lamellae/proofread_answers.csv` |
| Which lamella labels may be poor | `results/lamellae/quality_alarm.csv`, `review_list_lamellae.csv` |
| All validation numbers in one place | `results/validation/report.txt` |
| The result of each held-out volume | `results/validation/per_roi_vesicles.csv`, `per_roi_placenta.csv` |
| True quality of the labelled volumes | `results/evaluation/report_3d.txt`, `true_quality_*.csv` |
| Where the errors probably are | `results/maps/<dataset>/*.png` |
| The test of the maps | `results/maps/maps_report.txt` |
| What an expert should check first | `results/review_priority.csv` |

The per-ROI copies of the rankings (`ranking_CryoET/`, `ranking_WL/`,
`ranking_lamellae/`) and the `look/` pictures are written by `rank` and `look` but
are not kept in git: they repeat the files above or are only quick looks.

## 7. How it works

```mermaid
flowchart LR
    A["Candidate masks<br/>of one ROI"] --> B["Read and standardise<br/>(preprocessing/)"]
    B --> C["Shape measures of<br/>each candidate on its own<br/>(features.py)"]
    C --> D["Relative to the other<br/>candidates of the ROI<br/>(model.py)"]
    D --> E["Extra-trees score<br/>(model.py)"]
    S["Real + deliberately<br/>damaged examples<br/>(simulate.py)"] -.trains.-> E
    E --> F["Ranking CSV<br/>(pipeline.py)"]
    E --> G["Error maps and<br/>review priority<br/>(maps.py)"]
    L["Lamella labels<br/>+ SEM image"] --> M["~170 measures per label<br/>(lamellae/find_proofread.py)"]
    M --> N["Logistic regression:<br/>proofread label"]
    M --> O["Extra-trees:<br/>quality alarm"]
    N --> F
    O --> G
```

**3D data (vesicles and placenta).**

1. Read and standardise every candidate mask (`preprocessing/`).
2. Measure its shape defects as shares of its own size: roughness, tiny
   fragments, thick blobs, gaps, flat cut faces, closed rings (vesicles), plus its
   labelled volume (`features.py`).
3. Express each measure relative to the other candidates of the same ROI
   (z-scores, `model.py`).
4. An extra-trees model, trained on real and deliberately damaged examples, turns
   the measures into one score (`model.py`, `simulate.py`).
5. Sort each ROI best-first and write the CSVs (`pipeline.py`).

- **Vesicles:** the score is the plain average of two extra-trees models. One judges
  the shape and learned only from the 40 real candidates of the 5 volumes with
  ground truth. The other also uses the labelled volume and learned from those
  candidates plus copies in which 10%, 30% or 50% of the vesicles were deleted, so
  it notices missing vesicles. A separate placement check compares each candidate
  with the tomogram and warns if its border contrast is below 55% of the median of
  its volume. On the 40 candidates with ground truth it caught all 40 when they
  were shifted by 2 voxels along both in-plane axes, and raised no alarm on the
  originals; the threshold was chosen on the same data.
- **Placenta:** two ground truths are too few, so the model learned from 4620
  damaged copies of 330 blocks: 160 cut from the two ground truths (half of them
  inverted) and 170 random tissue-like patterns, which cover the sparser volumes.
  Each block is damaged on purpose by cut-outs, erosion, dilation, noise, surface
  bites and network-like errors, each kind alone (light and heavy) and, in four
  extra copies per block, two or three kinds combined (14 copies per block). The
  labelled volume is also one of the measures.

**2D data (lamellae)** (`lamellae/find_proofread.py`). About 170 measures per label
describe where borders sit relative to the image edges, how rough they are and how
the label differs from the other labels of its image. A logistic regression learns
what is typical of the proofread label.

- **Quality alarm:** a ranking always has a winner, even if every label is poor. A
  second model (extra-trees) judges each label alone and estimates its Dice. Labels
  below the alarm limit are marked `ask_expert`, and images where no label passes
  are named. The limit is set on training data only: 1% of the proofread labels
  there score below it.
- **Odd patch warning:** marks an answer whose chosen label has a connected region
  that all other labels disagree with and that is larger than in 97% of the
  proofread training labels. It does not change the answer.

## 8. Tests behind the numbers

To reproduce: `python main.py evaluate`, then `python main.py validate`
(all numbers in `results/validation/report.txt`).

- **Nested estimate.** With the tree settings also chosen inside the
  leave-one-volume-out loop, the mean Spearman is 0.89 for vesicles (0.69 to 0.95)
  and 0.87 for placenta (0.84 and 0.89). This is still optimistic: which shape
  measures to use, the two-model average for the vesicles and the extras that were
  tried and dropped were all chosen while looking at the same volumes.
- **Chance check.** Each volume's Spearman was compared with random orders of its
  candidates (one-sided). Vesicles: p = 0.001, 0.001, 0.0005, 0.0002 and 0.03
  (CryoET042); placenta: p = 0.002 (WL011) and 0.0003 (WL019).
- **Shuffled answers.** With the training Dice values shuffled, the Spearman falls
  to -0.22 for vesicles and -0.15 for placenta (lamellae: 23.9%, i.e. guessing), so
  the models learn real signal.
- **Simple baselines.** Labelled volume alone gives 0.15 for vesicles but 0.74 for
  placenta (WL011: 0.90, above our 0.84), so for the placenta much of the signal is
  the amount of tissue labelled. An untrained PCA score of the same measures reaches
  0.38 (vesicles) and 0.12 (placenta); it is used only as a cross-check.
- **Missing vesicles.** Copies of held-out candidates with 10%, 30% or 50% of the
  vesicles deleted score below every real candidate of their volume in 29%, 71% and
  97% of cases.
- **One type of damage left out (placenta).** Leaving surface bites out of training
  dropped WL011 from 0.78 to 0.06 in the first version, so it had partly learned the
  type of damage. The final version adds copies with two or three kinds combined:
  the worst case is now 0.57, and 9 of the 12 tests stay at 0.79 or above, while the
  mean (0.88) and nested estimate (0.87) are unchanged. The change, made by a rule
  fixed in advance, altered the top pick in 11 of the 20 real volumes (the old
  winner is always in the new top three); two test volumes cannot tell which
  version ranks the real volumes better.

  ![Placenta: one type of damage left out of training](docs/figures/3_robustness_placenta.png)

- **Do the simulated placenta examples look real?** A linear classifier cannot tell
  them from the 200 real candidates (AUC 0.50); an extra-trees classifier can
  (AUC 0.95; 0.93 to 0.94 when every simulated group is cut to 10 candidates like
  the real volumes). This is a limitation; the model was not changed because of it.
  To reproduce: `python scripts/realism_check.py`.
- **Lamellae.** With one segmentation model left out of training, the proofread
  label is still found in 82% to 89% of images. The quality alarm, tested on the 507
  model labels, found 25 of the 33 poor ones (Dice below 0.85) and flagged 52 in
  total; the area under the risk-coverage curve is 0.017 (random order 0.044,
  perfect 0.011). The odd patch warning marked 10 answers, 4 of them wrong (13 were
  wrong in total); the idea came from looking at these mistakes, so it still needs
  testing on new images.
- **Input check by a second program.** The team's separate preprocessing code
  checked every vesicle and lamella file: its file lists match ours exactly (376
  vesicle candidates, 676 lamella labels) and every file's content is identical.

## 9. Spatial error maps

`python main.py maps` (after `rank`) marks, in each ROI's **top-ranked** candidate,
where errors are likely. Each map uses that one candidate only (plus its image for
the lamellae); candidates are never compared.

| Dataset | Images | What is marked |
|---|---|---|
| Vesicles | `results/maps/vesicles/CryoET001.png` ... (all 47 volumes) | membrane pieces that do not close into a ring in their slice (open membrane), tiny fragments, thick blobs |
| Placenta | `results/maps/placenta/WL001.png` ... (all 20 volumes) | rough surface, narrow gaps, tiny fragments, flat cut faces |
| Lamellae | `results/maps/lamellae/img_XXXX_<label>.png` (the 6 labels with the lowest estimated Dice) | label borders (red) that do not lie on a visible edge in the SEM image |

![Error map of the top-ranked vesicle candidate, CryoET042](docs/figures/5_map_vesicles_CryoET042.png)

**How to read the 3D maps:** each image has two panels (three for the volumes with
ground truth). The left panel shows one slice, the one with the most flagged
voxels, coloured by kind of problem (legend in the image). The middle panel shows,
for each region, the flagged voxels summed over all depths; each numbered box is
one region (a 32 x 32-voxel column for the vesicles, a 64-voxel cube for the
placenta), numbered by how many flagged voxels it holds, so box 1 is the place to
look first. For the placenta the boxes are 3D cubes, so the brightest colour is not
always in box 1. The right panel, where it exists, shows the true errors for
comparison. More examples: [placenta](docs/figures/6_map_placenta_WL011.png),
[lamella](docs/figures/7_map_lamella_img_0141.png).

**Tested on the ground truth:** flagged voxels are wrong 1.6 (vesicles), 6.3
(placenta) and 2.6 (lamellae) times as often as the rest, and the flags beat the
rest in 37 of 40, 20 of 20 and 504 of 507 candidates. The maps show **what kind**
of problem sits **where**; for choosing which vesicle regions to check they add
little (top 5 regions hold 25% of the errors, the 5 regions with the most label
24%, random 8%). They cannot show errors far from the candidate, such as a whole
vesicle that was missed.

## 10. Review strategy

![Where an expert should look first](docs/figures/4_review_strategy.png)

`results/review_priority.csv` lists, across all three datasets, what an expert
should check, in order. Expert time goes first to places where a wrong result would
actually be used:

1. **Tier 1, nothing usable** (2 items): lamella images where no label passes the
   quality alarm (img_0015, img_0112); vesicle top picks flagged by the placement
   check (none in this run).
2. **Tier 2, the top pick is doubtful** (17 items): the chosen lamella label is
   flagged by the alarm, has a region no other label has, or has confidence below
   0.5; 3D volumes where the PCA cross-check disagrees with our order (CryoET002).
3. **Tier 3, where to look** (381 items): the flagged regions of each 3D top pick,
   most flags first; then flagged lamella labels that are not the top pick.

Within a ROI the ranking itself is the first triage: experts only need the top pick
unless it lands in tier 1 or 2. The 3D scores cannot rank volumes against each other
(the 3D alarm failed), so for 3D the tiers rely on warnings and maps, not on a
quality estimate.

## 11. Versions compared

Every change tried after the first full version, tested on the same few volumes
with ground truth. Listing them shows how much choosing was done on that data.

| # | What was tried | Result | Decision |
|---|---|---|---|
| 1 | First full version | Vesicles 0.90, placenta 0.88, lamellae 92% | Base of the final method |
| 2 | Image contrast as a model input (vesicles) | Better in 1 of 5 volumes (CryoET008 0.74 to 0.83) | Not kept; used only as the placement warning |
| 3 | 3D quality alarm | About 0.78 whatever share of vesicles was missing | Failed; 3D scores are relative only |
| 4 | Placenta damage kinds combined | Mean unchanged; worst left-out damage 0.06 to 0.57 | Kept, by a rule fixed before the run |
| 5 | Changing the lamella model after studying its 13 mistakes | 12 of 13 picked a label with Dice of at least 0.95 | Not changed: a fix would be tuned on the mistakes |
| 6 | Map regions ranked by share of flagged voxels | Worse than random (3% of errors in the top 5 regions) | Ranked by count instead |
| 7 | Edge contrast as a placenta measure | +0.16 and -0.38 on the two volumes | Not kept (rule fixed before the test) |

The full story is in [docs/ITERATIONS_AND_DECISIONS.pdf](docs/ITERATIONS_AND_DECISIONS.pdf).

## 12. Limitations

- **Validation is small.** Five and two volumes leave a wide uncertainty, and
  several versions were compared on them, so expect somewhat lower results on new
  data. With 8 candidates a single volume's Spearman must reach about 0.64 to stand
  clear of chance at 5% one-sided; CryoET042 (0.69) passes only the one-sided test.
- **There is no quality alarm for the 3D data.** The 3D alarm flagged 0 of 61 poor
  vesicle candidates (its estimates ranged only from 0.71 to 0.86 against limits of
  0.68 to 0.71) and estimated the one poor placenta candidate (Dice 0.73) at 0.88.
  Measures taken as shares of a candidate's own size cannot see missing objects.
- **The 3D scores use only the segmentations, not the images.** Ten image-based
  measures were tested and none followed the true quality reliably. For the
  placenta, a well-shaped segmentation in the wrong place would not be noticed.
- **Simulated damage is not real damage.** The 3D models learned the kinds of damage
  in this challenge; other errors may be ranked badly (see the realism test above).
- **Dice is not the whole story.** Object F1 (share of vesicles found) and Dice
  agree only at a mean Spearman of 0.61 (`results/evaluation/report_3d.txt`).
- **Scores are only comparable within one ROI**, not between ROIs.
- **The vesicle score depends on closed rings.** It suits membrane labels, not
  filled vesicles.
- **The lamella model partly recognises the annotator's style**, so its confidence
  is not a quality score.
- **Roundness** (vesicles) and **brightness cues for false patches** (lamellae) were
  tested and dropped: roundness hardly added to the ring measures (0.86 to 0.88),
  and the brightness cues did not improve accuracy.
- The lamella source dataset (Zenodo record 21804785) was not used, as required by
  the rules.

## 13. Use of Valency

We connected the Valency MCP server (Bond) to Claude, following the organisers'
guide, and used it as our literature layer from the first idea to the final
write-up. Claude searched Valency, opened the papers and helped us read them; we
asked the questions and made the decisions. It mattered most in three places:

- **Method.** It found the papers that set the shape of our method.
- **The placenta model.** A warning we found through Valency led to the test that
  caught the model's biggest weakness (the "one type of damage left out" test above).
- **Honesty of the write-up.** Reading the cited papers in full showed that five of
  our claims went further than their sources, and we corrected them.

The full account, with the searches and papers: **[docs/valency.md](docs/valency.md)**.

## 14. Code guide

### Repository layout

```
main.py                  entry point: python main.py <command>
requirements.txt         pinned packages
src/unlabeled/
  cli.py                 command-line options, runs the chosen command
  config.py              all settings and folder paths
  files.py               finds the datasets, groups candidates by ROI, checks sizes
  preprocessing/         masks.py (read a mask), images.py (prepare tomograms)
  features.py            shape measures of one candidate
  simulate.py            damaged copies of the ground truth for training
  model.py               scores (extra-trees), PCA cross-check, 3D alarm
  placement.py           vesicles: warns if a mask is not on the dark membranes
  metrics.py             Dice, object F1, Spearman
  pipeline.py            'rank', 'evaluate', 'train'
  validation.py          'validate' for the 3D data
  validation_lamellae.py 'validate' for the lamellae
  look.py                'look'
  check.py               'check'
  maps.py                'maps': spatial maps of likely errors, their test, review priority
  readmes.py             the README.txt written into each results folder
  cache.py               measurement cache
  device.py              CPU/GPU choice
  lamellae/              find_proofread.py (2D model and alarm), unlabeled_qc.py (helpers)
scripts/                 make_figures.py (docs/figures), realism_check.py (realism test)
tests/                   test_smoke.py, test_commands.py
data/
  raw/                   challenge datasets (not in git; see section 5.2)
  training/              training tables the 3D models learn from
  cache/                 saved measurements (not in git; created on the first run)
models/                  trained lamella model of the frozen run (remade by 'rank' when key.csv exists)
results/                 output of the frozen run = the hand-in (see section 6)
docs/                    PROJECT_DESCRIPTION.pdf, ITERATIONS_AND_DECISIONS.pdf, valency.md, figures/
```

### Pipeline steps and their code

| # | Step | Code | Status |
|---|---|---|---|
| 1 | Group the files | `files.find_volumes` | done |
| 2 | Standardise the masks | `preprocessing/masks.py`, `files.check_volumes` | done; wrong size reported, broken mask ranked last |
| 3 | Look before measuring | `look.py` | done |
| 4 | True quality where known | `metrics.dice`, `metrics.object_f1` | done (`evaluate`) |
| 5 | Shape of each candidate | `features.shape_cues`, `ring_cues` | done |
| 6 | Measure for missing objects | `volume` cue; `simulate.copies_without_vesicles` | done; score falls at 10/30/50% deleted |
| 7 | Compare within the ROI | `model.model_input` | done; masks never overlaid |
| 8 | Training examples | `simulate.py`, `pipeline.train` | done; placenta damage also combined |
| 9 | Learn the weights | `model.fit_and_score`; `lamellae/find_proofread.py` | done |
| 10 | Label-free cross-check (PCA) | `model.fit_pca`, `model.pca_score` | done; README names disagreeing ROIs |
| 11 | Validate, then freeze | `validation.py`, `validation_lamellae.py` | done (`results/validation/`) |
| 12 | Rank and write the CSV | `pipeline.rank_3d`, `rank_2d`; `check.py` | done; `check` PASS |
| 13 | Quality alarm | `lamellae/find_proofread.py` (2D, `fit_quality`); `model.fit_alarm` (3D) | 2D done; 3D tested and failed, so 3D scores are relative |

The code began as a single-file version by Debora Ferrari and was restructured
into this package without changing any function; the vesicle and placenta
rankings were identical to hers.

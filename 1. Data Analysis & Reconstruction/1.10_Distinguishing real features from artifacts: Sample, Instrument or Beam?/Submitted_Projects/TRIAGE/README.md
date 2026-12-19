# TRIAGE: what changed in a TEM image series, the sample, the instrument or the beam?

Mic Hackathon 3 (Dec 2026), challenge 1.10 (repo challenge `05-sample-instrument-beam`,
[Advanced-EM/TEM-view-hackathon-2026](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/main/challenges/05-sample-instrument-beam)).

Given a 5-frame TEM series, its stage log and its metadata, TRIAGE answers three questions:

1. **Origin.** Did the change come from the **sample**, the **instrument** or the **beam**? A 9-input softmax logistic regression does this.
2. **Instrument kind** (bonus, instrument cases only). Was it a **detector** fault (hot pixels, bad column), **drift**, or
   **optics** (focus, astigmatism)?
3. **Onset frame** (bonus, instrument cases only). At which frame (1 to 4) did the fault start?

Every input is a physical measurement with a literature source (see [How we used Valency](#how-we-used-valency)).
The models are small enough to read off their weight tables.

---

## Quick start

```bash
pip install -r requirements.txt
python code/run_final.py          # origin + kind + onset for the organizer dev and test cases, from cached features (seconds)
```

Expected output (`results/final_scores.txt`):

```
Main LR v2 on organizer dev: 26/30 right | macro-F1 0.866 | official-style 89.1
Kind + onset, 3 x 5-fold CV on the 100 simulated instrument cases of NF1 + NF2:
  kind 77.3% | onset exact 77.7% | onset within 1 frame 96.0%
Kind + onset, trained on NF1 + NF2, held-out check on NF3 (100 instrument cases, never used to fit):
  kind 81.0% | onset exact 80.0% | onset within 1 frame 92.0%
```

Other entry points:

```bash
python code/train.py                                   # retrain the origin LR on the 300 sim cases, score dev
python code/train.py --recompute --cv                  # recompute origin features from the .npz series, redo the L2 choice
python code/run_final.py --recompute                   # recompute the kind/onset features from the .npz series (~8 min, 4 cores)
python code/predict.py data/organizer preds.csv --split dev --labels data/organizer/dev_labels.csv
```

`--recompute` and `predict.py` need the raw `.npz` series (see [Data](#data)); the simulated ones are included.

## Data

**Our simulated dataset is included** (`data/sim_*/series/*.npz`, 600 series, about 60 MB). Each `.npz` has `frames`
(5 x 112 x 112 counts) and `stage_nm` (logged stage position per frame), in the organizers' layout. Labels are in
`dev_labels.csv` / `labels.csv`, and the injected artifact, onset frame, defocus and thickness are in `truth_details.csv`.
They were made with the TEM-view simulator (commit 54f8bba), with settings fitted to the organizer cases, using the
generator scripts in each folder. The **organizer** frames are not included; get them from the challenge repo above.

| Folder | What | How it was made |
|---|---|---|
| `data/organizer/` | 90 organizer cases: 30 labelled dev, 60 unlabelled test | Organizers (frames not included: copy `series/` from the challenge repo) |
| `data/sim_NF1/` | 100 cases we simulated (`syn03-*`), **training** | Regenerate with `make_series_v2.py` and TEM-view (commit 54f8bba) |
| `data/sim_NF2/` | 200 class-balanced cases we simulated (`syn04-*`), **training** | `make_balanced.py` + `make_series_v2.py` |
| `data/sim_NF3_timing_fix/` | 300 new simulated draws of the same case plans, **held-out check only** | `gen/` scripts |

Training uses only our 300 simulated cases (NF1 + NF2). The 30 organizer dev cases serve as the test set: they are
scored, never fitted, and no setting was picked from them. `truth_details.csv` in each sim folder gives the injected artifact
and its onset frame, which is the only ground truth for kind and onset.

## Pipeline

### 1. Origin: sample / instrument / beam (`code/features.py`, `code/model.py`)

For each case, the logged stage move is undone first (stage nm to px, Fourier shift, crop to the shared area). Then 9 inputs are computed:

| # | Input | What it detects |
|---|---|---|
| 1 | log(1 + hot pixels) | Detector hot pixels: brighter than 3.5x their 5x5 median in both of the last two frames |
| 2 | bad column (0/1) | A new column whose mean is off from its neighbours by at least 0.3 |
| 3 | unlogged drift | Shift left after undoing the stage log (phase correlation), capped at 20 px |
| 4 | contrast change | Biggest change of shot-noise-corrected block contrast, sqrt(var - mean) in 8x8 blocks, frame k vs frame 0 |
| 5 | step share | Biggest single contrast step / sum of steps: one jump suggests a knob was turned, gradual change suggests dose |
| 6 | knock-on flag | Graphene imaged above 86 kV, the carbon displacement threshold |
| 7 | dose z in material | log10 dose rate, standardised within material |
| 8 | lattice phase residual / material reference | Bragg-peak phases after removing the stage move and the best rigid shift. A pure translation leaves nothing; focus or astigmatism changes leave a residual (geometric phase analysis, Hytch et al. 1998) |
| 9 | Thon-ring ratio z in material | Ripple in the log power-spectrum ratio of neighbouring frames. A focus change moves the Thon rings (Rohou and Grigorieff 2015) |

Next, the inputs are standardised and fed to a softmax LR with balanced class weights and L2 = 3. L2 was picked by 5-fold CV on the simulations, averaged over 3 splits.
One hard rule follows: **MOF can only be beam**, because the challenge's MOF cases are all beam-sensitive.

Weights (standardised scale, `model/lr_model.json`):

| Input | sample | instrument | beam |
|---|---|---|---|
| log1p(hot) | 0.13 | 0.43 | -0.56 |
| bad column | -0.20 | 0.74 | -0.54 |
| drift | 0.25 | 0.29 | -0.54 |
| contrast change | -0.05 | 0.23 | -0.18 |
| step share | 0.06 | -0.14 | 0.08 |
| knock-on flag | -0.41 | -0.51 | **0.92** |
| dose z | -0.34 | -0.24 | 0.58 |
| phase residual | -0.67 | **1.06** | -0.38 |
| Thon-ring ratio | -0.50 | 0.62 | -0.12 |

### 2. Instrument kind (`code/bonus/`)

This step runs only on cases the origin LR calls **instrument**. A single 3-class softmax LR (C = 0.3, balanced classes) is trained on
the 100 simulated instrument cases. The kind labels are hot pixels or column → detector, drift → drift, focus or astigmatism → optics.
Each input is signed-log transformed, centred on its training median, divided by its IQR and clipped to ±8.

| Input | What it detects |
|---|---|
| hot-pixel jump | New bright pixels that appear and stay (count jumps and does not fall back) |
| column jump | A camera column that suddenly reads too bright or too dark, and stays |
| camera-fixed pixels | Hot pixels at the same *camera* position in 2 or more frames. A stuck pixel stays put while the stage moves the specimen |
| drift correlation gain | How much the frame-to-frame match improves when an extra shift beyond the stage log is allowed |
| image vs stage-log distance | Size of that unexplained motion, in nm |
| correlation-loss step | Biggest one-step drop in noise-normalised correlation with frame 0 |
| Thon-ring ratio, vs frame 0 and per pair | Ripple of the radial power-spectrum ratio (reduced chi²; about 1 = noise only) |
| ellipse, vs frame 0 and per pair | Two-fold (cos 2θ) part of the spectrum ratio: rings turning elliptical (astigmatism) |

Main weights (`model/kind_model.json`): **detector** rises with column jump (+0.63) and camera-fixed pixels (+0.20).
**Drift** rises with drift gain (+0.73), image-vs-log distance (+0.80) and loss step (+0.77). **Optics** rises with the
two Thon-ring inputs (+0.65, +0.60). The ellipse inputs get small weights (≤ 0.24). We kept them as a physical astigmatism
check, but they do not raise accuracy on our simulations.

### 3. Onset frame (`code/bonus/kind_model.py`)

The onset rule depends on the predicted kind:
- **detector:** the first frame where the hot-pixel or bad-column count jumps up and stays up (max over split points of min(after) − max(before)).
- **drift:** the first frame pair where the image leaves the stage log (correlation gain > 0.7).
- **optics:** the step position of the cumulative Poisson-normalised frame-to-frame change. BIC chooses between flat, one step and a straight line
  (change-point detection, Maidstone et al. 2017).

The measurement code for the kind inputs and the onset rules (`code/bonus/tem_diagnosis/`) comes from our teammate's
CisTem-inspired pipeline, copied unchanged.

## Results

**Origin, organizer dev (30 cases, used only as a test set):** 26/30, macro-F1 0.866, official-style 89.1.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| sample (10) | 0.80 | 0.80 | 0.80 |
| instrument (10) | 1.00 | 0.80 | 0.89 |
| beam (10) | 0.83 | 1.00 | 0.91 |

The four misses are 021 (SrTiO₃, instrument → sample), 055 (protein, instrument → sample), and 060 (Si) and 070 (SrTiO₃), both sample → beam.
On held-out sim NF3 (300 cases) it scores 247/300.

*Crystal rule:* adding the hard rule "Au / Si / SrTiO₃ can never be beam" (`CRYSTAL_RULE = True` in `code/model.py`)
gives **28/30, official-style 92.4, NF3 271/300**. We left it off so that the model's beam decision comes from measurements, not a material rule.

**Kind and onset (validated on simulation only; the organizer labels give origin only):**

| Check | Kind right | Onset exact | Onset ±1 frame |
|---|---|---|---|
| 3 × 5-fold CV, 100 sim instrument cases (NF1 + NF2) | 77.3% | 77.7% | 96.0% |
| Held-out NF3, 100 sim instrument cases | **81.0%** | **80.0%** | 92.0% |

Per artifact on NF3 (kind / onset): column 100% / 79%, hot pixels 89% / 79%, drift 81% / 81%, focus 75% / 95%,
astigmatism 62% / 67%.

**Test submission** (`submission.csv`, 60 unlabelled organizer cases): 21 sample / 17 instrument / 22 beam. The 17 instrument
cases split into 6 detector, 3 drift and 8 optics. Columns: `case, origin, instrument_kind, onset_frame`.

## Limitations

- **Small real test set.** With 30 dev cases, one case moves the score by 3 to 10 points.
- **Simulation-only bonus validation.** Kind and onset have no organizer labels.
- **Astigmatism is the weakest kind.** In our simulations, graphene and SrTiO₃ show almost no Thon rings, so neither the ring
  ripple nor the ellipse measure can see an astigmatism change there.
- **Six known materials only.** The phase residual and Thon-ring inputs are scaled per material (Au, Si, SrTiO₃, graphene, protein, MOF), so a new material
  needs its own reference.
- **Metadata leans on the simulator.** kV and dose separate beam from non-beam almost perfectly in both the organizer data and our simulations, and our
  simulations copied those ranges, so simulation CV is not independent proof of that part.
- **Uncalibrated probabilities.** No "not sure" threshold was tested.

## How we used Valency

We used Valency (through its MCP in Claude) as our literature tool from day two. All references except Hytch et al. (1998) were found
through it, and it shaped the model directly:

- **Hot pixels and knock-on.** A literature map of detection features per cause pointed to persistence-based hot-pixel detection
  (Shigematsu and Sigworth; McLeod et al.) and to graphene's near-zero knock-on cross section at 80 kV (Meyer et al. 2012).
  Both became inputs, and the knock-on flag with dose took the model from 18/30 to 23/30.
- **Thon-ring ratio.** Dividing frame spectra so that only moved Thon rings ripple (Meyer, Kirkland and Saxton 2002; Rohou and Grigorieff
  2015) raised held-out NF3 from 263 to 271/300.
- **Lattice phase residual.** Geometric phase analysis papers (Rouvière and Sarigiannidou 2005; Hytch and Plamann 2001) led to the
  single biggest gain (23/30 → 28/30).
- **Onset.** Step-versus-rate change-point fitting (Maidstone et al. 2017) is the onset rule for optics faults.
- **Tested and dropped.** Beam-damage, protein and astigmatism searches produced features we tested and documented but did not adopt
  (see `docs/`).

## Repository layout

| Path | What |
|---|---|
| `code/features.py`, `code/model.py` | Origin features from raw series; origin LR, hard rule, scorer |
| `code/train.py`, `code/predict.py` | Train and score the origin LR; apply it to any folder in the organizer layout |
| `code/run_final.py` | Full pipeline: origin + kind + onset, CV and NF3 checks, organizer predictions |
| `code/bonus/` | Kind/onset features (`bonus_features.py`), kind model and onset rules (`kind_model.py`), teammate's `tem_diagnosis/` |
| `model/` | Trained models (`.joblib`) and readable weights (`.json`) |
| `features/` | Cached features for every set |
| `results/` | Dev and test predictions, score summaries |
| `submission.csv` | Final test submission |
| `docs/` | Write-ups of individual feature experiments |

## Tools and credits

- TEM-view (commit 54f8bba) for simulation.
- The Valency MCP for literature search.
- Claude for coding and analysis.
- The kind/onset measurement code is by our teammate (CisTem-inspired pipeline).

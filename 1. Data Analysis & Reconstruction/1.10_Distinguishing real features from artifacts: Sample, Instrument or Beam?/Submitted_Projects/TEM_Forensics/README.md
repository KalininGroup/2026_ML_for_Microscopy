# TEM Forensics: trained in the twin

**Did the specimen move, did the microscope change, or did the beam damage the sample? The classifier is fitted only to series we generated with the organizer's own simulator. We then evaluate it on the 30 labeled development series. Those labels shaped earlier design decisions, so this is a development evaluation, not an independent test.**

Microscopy Hackathon 2026 · Challenge 1.10 (TEM-view challenge 05) · Alif Jawad, University of Arizona

**Code:** [https://github.com/Alif1831/TEM-Forensics](https://github.com/Alif1831/TEM-Forensics) · **Video and summary (Google Drive):** [https://drive.google.com/drive/folders/1sZQgSXq7QIPXnGyCAFZpVij_cVs-sNl_?usp=sharing](https://drive.google.com/drive/folders/1sZQgSXq7QIPXnGyCAFZpVij_cVs-sNl_?usp=sharing)

[Two-page summary](docs/TEM_Forensics_Summary.pdf) · [Test predictions](outputs/predictions.csv) · [Per-case diagnoses and review flags](outputs/diagnoses_test.csv) · [Methods and label-use record](docs/METHODS.md) · [Organizer's challenge](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/main/challenges/05-sample-instrument-beam)

![Two labeled series: case 073 and case 079](figures/fig_cases.png)

## Why a twin

Version 2 scored 30/30 on the labeled series, but those 30 cases had also been used to write its rules. The challenge data come from TEM-view, a public simulator. We ran it headless and generated **1,836 five-frame series**. Each is labeled by the regime that generated it:

| Generation regime | What is done | Series |
|---|---|---:|
| sample | stage moves only (log error 0.02 nm), beam on at a non-damaging rate | 636 |
| instrument | the same, plus one of: focus step, astigmatism step, unlogged drift, hot pixels, column gain, at a random onset frame | 663 |
| beam | the same beam-on evolution in a damaging dose regime | 537 |

The labels describe what we *did*, not an observed damage state.

### What used the 30 labels

Only twin series enter the final fit. The labels influenced the project in four places. **(1)** The v2 rule thresholds were designed on them, and v3 uses the v2 verdict and reason as 12 inputs. **(2)** After generator v1 (21/30), we compared twin and labeled feature distributions, then revised the generator. **(3)** A pre-set check asked whether adding the labels to training would help in leave-one-out. It did not (25/30), so they were left out. **(4)** The unlabeled test inputs informed the generator through label-free statistics: contrast, stage steps, dose ranges and the apoferritin jump. Read every 30-case number below with this in mind.

## Results

| Method | Fit on | 30 labeled series (correct · score) | Twin series (score) |
|---|---|---:|---:|
| Organizer baseline | rules | 17 · 51.2 | 55.5 |
| v2 hand rules, as published | the 30 labels | 30 · 100 *(fit to these cases)* | n/a |
| v2 rules, reference recalibrated on twin controls | twin | 25 · 74.4 | 82.4 (5-fold) |
| v3, 27 evidence features (includes acquisition metadata) | twin | 24 · 74.7 | 92.1 (5-fold) |
| **v3, 27 features + 12 v2 rule outputs (submitted)** | **twin** | **26 · 78.1** | **92.8 (5-fold)** |

The score is the organizer's formula: the mean of macro-F1 on all cases and on graphene and apoferritin alone. In twin cross-validation, the rule reference is recalibrated inside each training fold.

* **Most of the gain is in unchanged specimens.** On sample series, v3 gets 8 of 10 right, compared with 1 of 10 for the baseline. The baseline called four of them instrument and five beam. For instrument series, v3 gets 9/10 (baseline 8/10). For beam it gets 9/10 (baseline 8/10).
* **Apoferritin is the weak spot.** v3 gets all 23 non-apoferritin cases right, but only **3 of 7 apoferritin** cases, against 4 of 7 for the baseline. Apoferritin makes up 14 of the 29 contested hidden series.
* **Image evidence carries most of the signal, but metadata helps** (`outputs/ablation_metadata.json`):

| Inputs | Twin score | 30 labeled (correct · score) | Test calls changed vs submitted |
|---|---:|---:|---:|
| Submitted, 39 inputs | 92.8 | 26 · 78.1 | 0 |
| Drop dose and kV (rules still see them) | 91.4 | 26 · 78.5 | 2 |
| Drop all direct metadata (rules still see specimen and dose) | 90.7 | 25 · 76.5 | 4 |
| **Strict image-only:** frames, stage log and pixel size, 18 inputs | 88.8 | 24 · 72.6 | 8 |
| Metadata only: kV, dose, counts, specimen | 64.6 | 22 · 69.9 | 24 |

In the twin, dose separates the beam regime from the others perfectly by construction. This is true for graphene (non-beam ≤ 760 and beam ≥ 4,827 e⁻/Å²/s) and apoferritin (≤ 0.899 and ≥ 0.922). The strict image-only model shows that the frames alone still carry most of the signal. Adding inputs step by step (`ablation_metadata.json`): strict image-only 72.6, plus direct metadata 74.7 (+2.1; contested 64.6 → 69.4), plus the v2 rule outputs 78.1 (+3.4; contested unchanged at 69.4). The rules themselves still see dose and specimen, so "image-only" applies only to the strict variant.

### Mechanisms each method misses (twin, 5-fold)

![Accuracy by generating mechanism](figures/fig_by_kind.png)

The baseline gets 64% of stage-only twin series wrong: 343 of 636 called instrument and 64 called beam. On twin data, the v2 rules miss 76% of column-gain defects and 46% of astigmatism steps. v3's weakest mechanism is column gain (57%).

### Bonus: artifact kind and onset frame

Truth is known for twin series. The joint scores below require the origin call to be right as well. Denominator: all 663 twin instrument series, 5-fold.

| Must be right | Correct | Rate |
|---|---:|---:|
| Origin (instrument) | 551 | 83.1% |
| Origin + kind (5 classes) | 466 | 70.3% |
| Origin + exact onset frame | 427 | 64.4% |
| Origin + onset within one frame | 518 | 78.1% |
| **Origin + kind + exact onset** | **363** | **54.8%** |

When a series is already known to be instrument, kind is 82% correct and onset is 69% exact (89% within one frame). Hot pixels are easiest: 108/128 fully right. Column gain is hardest at 40/147. **Case 073** in the figure above shows the limit of a learned onset. Hot pixels *and* a bright column appear at F4. v3 calls hot pixels at F3, while v2 and the frames put the onset at F4. The kit releases no official onset labels.

### When would an instrument alarm fire? (retrospective replay, not a real-time test)

We replay each twin series frame by frame (5-fold CV) and ask the model, after every new frame, whether the series is instrument (`forensics/alarms.py`, `outputs/alarms.json`). Of the 663 instrument series:

* 558 (84.2%) are called instrument at the frame where the event starts;
* 463 (69.8%) are *first* called instrument exactly at onset, 113 earlier than the event (premature), 22 later, and 65 never.

| Frames seen | Event already started | Event still in the future | Sample-only series |
|---|---:|---:|---:|
| 2 | 148/168 (88%) | 101/495 (20%) | 127/636 (20%) |
| 3 | 290/334 (87%) | 36/329 (11%) | 58/636 (9%) |
| 4 | 427/503 (85%) | 9/160 (6%) | 36/636 (6%) |
| 5 | 551/663 (83%) | – | 26/636 (4%) |

Early in a series, a call on a future event is about as likely as a false call on an unchanged specimen. Any alert policy is a trade-off:

| Alert policy | Instrument series alerted (of 663) | False alerts, sample (of 636) | False alerts, beam (of 537) |
|---|---:|---:|---:|
| Alert on first instrument call | 598 | 156 | 9 |
| Alert after two consecutive calls | 443 | 49 | 2 |
| Alert only on the full series | 551 | 26 | 2 |

We recommend alerts as prompts for an operator check, never as automatic stopping.

### Review flags, not guarantees

Every row in `outputs/diagnoses_test.csv` and `diagnoses_dev.csv` has a suggested next check, so the operator always knows what to look at. A row is **flagged** when any of three signals fires; flagged rows get a check that separates the predicted origin from its rival, unflagged rows get a check that confirms the predicted origin.

* **conformal_set:** split-conformal set at α = 0.05. It comes from a separately fitted model whose reference and classifier saw only the proper-training split, using exact rank 525 of 551 calibration scores. The coverage guarantee holds only for series exchangeable with the twin, and the challenge inputs are shifted. On the 30 labeled cases the set held the truth 27 times, but only 4 of 7 times for apoferritin. Seven test cases get two labels: 008, 027, 032, 040, 049, 061 and 087.
* **low_margin:** the submitted model's top-two probability gap is below 0.30 (8 test cases).
* **rule_disagrees:** the v2 rule verdict differs from v3 (12 test cases).

In total 16 of 60 test rows are flagged. On the 30 labeled cases, 9 rows are flagged and they catch 3 of the 4 errors (031, 050, 079). Case 085 is wrong without any flag, so an unflagged row is not proof.

## Twin-vs-release findings for the organizers

![Apoferritin contrast relative to frame 1](figures/fig_bio_jump.png)

1. **A common apoferritin jump.** In 20 of 21 released apoferritin series, contrast rises ×1.33–1.52 between frames 2 and 3. It appears across the released exposure rates (0.27–4.0 e⁻/Å²/s) and in all three labeled classes (the exception, 035, has ×1.13). Our TEM-view runs at the pinned commit did not show it. We observe it, but **its cause is unresolved**.
2. **Our twin copies the jump's size but reverses its spectrum.** In the released series, the jump raises high-frequency power more than low: the median change in log(H/L) is **+0.83**, positive in 20/21. Our injected global contrast gain gives **−0.14** (positive in 13/540). A global multiplier cannot change the ratio of two bands. It may contribute to the apoferritin errors, but we have not shown that it causes them. The v2 spectral branch fires on all 7 labeled apoferritin series. A frequency-dependent nuisance is the next generator fix (`outputs/fidelity.json`).
3. Released frames have 2–9× more contrast than TEM-view's default rendering in our runs. We matched contrast to the observed first frames (`forensics/real_input_stats.json`, recomputed by `forensics/fidelity.py`).

## How it works

1. **Generate** (`forensics/generate.py`). TEM-view runs headless through the organizer's kit. Specimen, voltage and pixel size come from the 90 public rows. We randomize defocus, corrector, stage path and counts. Images are binned 224→112, matched in contrast to real first frames, and given Poisson noise. Optical changes and drift act during acquisition. Hot pixels and column gain are added after counting noise. Dose regimes are a design choice. Graphene beam series run at 200 kV and non-beam series at 80 kV, or at 200 kV far below damaging rates, a choice motivated by knock-on studies (Meyer et al. 2012), not a sharp universal threshold. Apoferritin beam series use the upper half of the observed rates.
2. **Measure** (`forensics/engine_v2.py`, unchanged from v2). Every frame pair is registered near the stage log and in a wider search, and gets a shot-noise-corrected discrepancy. The engine also records detector outliers, column gain and band powers.
3. **Condense** (`forensics/features.py`). 27 named quantities, plus the v2 rule verdict and reason.
4. **Classify** (`forensics/final.py`). A regularized logistic regression is fitted to twin series. A depth-4 tree is shipped as a readable alternative (`outputs/tree_hybrid.txt`). Coefficients describe associations between correlated inputs. They are not physical causes.

## Run it

```bash
python -m pip install -r requirements.txt
bash run_all.sh                    # about 1 minute: fetches the kit, compiles, replays every number, then runs the tests
REGENERATE=1 bash run_all.sh       # rebuilds all twin movies into a fresh data/regen_<time>/ folder first (Node.js 20+, about 30 min)
```

Replay uses the shipped evidence (`data/features/*.jsonl.gz`, full pairwise evidence for all 1,836 twin and 90 challenge series) and twin metadata (`data/twin/meta_*.jsonl`). Raw twin movies are not shipped (220 MB). The organizer baseline's twin result is recomputed only with `REGENERATE=1`. Tests check the freshly written outputs: 60 unique rows that match the frozen submission, 1,836 unique twin IDs, 7,344 twin and 360 challenge feature records, and whole-tree compilation. Set `OMP_NUM_THREADS=1`. Without it, BLAS threads contend and evidence extraction runs about 50 times slower.

## Files

| File | Contents |
|---|---|
| `outputs/predictions.csv` | Submission: `case, origin` for the 60 test series. Identical to the v3 submission (`docs/predictions_frozen_v3.csv`) |
| `outputs/diagnoses_test.csv`, `diagnoses_dev.csv` | Probabilities, margin, conformal set, rule verdict, disagreement flags, flagged, kind, onset, suggested next check (every row) |
| `outputs/study.json`, `final.json`, `ablation_metadata.json`, `fidelity.json`, `by_kind.json`, `alarms.json` | Every number in this README |
| `docs/v2/` | The previous version's methods, summary and predictions. 52 of 60 test predictions agree with v3 |

## Limits

* The twin is our reconstruction. The organizer's generation script is not public. The apoferritin nuisance has the right size but the wrong spectral sign.
* Thirty development cases are coarse and were previously examined. One case moves the score by several points.
* The test predictions contain 26 instrument, 14 sample and 20 beam. If the split is balanced, at least six are wrong. We do not force quotas or hand-flip cases.
* Everything here is simulated. Charging, contamination and real detector physics are absent. The decisive next test is a real series with independently logged stage, optics, detector state and exposure.

## Credit

Challenge and data by Roberto dos Reis (Northwestern University). The [TEM-view hackathon kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026) and [TEM-view](https://github.com/Advanced-EM/TEM-view) are fetched, not redistributed. References: Meyer et al., *PRL* 108, 196102 (2012); Grant & Grigorieff, *eLife* 4, e06980 (2015); Guizar-Sicairos et al., *Opt. Lett.* 33, 156 (2008); Angelopoulos & Bates, arXiv:2107.07511; Barber et al., arXiv:2202.13415; Cawley & Talbot, *JMLR* 11 (2010). Original code is MIT licensed. AI assistance was used across versions: ChatGPT for the v2 evidence engine, and Claude for v3 development, analysis and writing. Two independent audits led to corrections of claims, uncertainty reporting and software; the 60 predictions did not change.

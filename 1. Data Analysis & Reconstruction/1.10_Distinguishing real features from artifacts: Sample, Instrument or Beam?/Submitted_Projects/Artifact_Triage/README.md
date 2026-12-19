# Is this change real?

**Explainable artefact triage for in-situ TEM series.** Given a short TEM series and its
stage log, decide whether what changed was the **specimen**, the **instrument**, or the
**beam** — and say so in a way a microscopist can check.

Microscopy Hackathon 3, problem **1.10 — Distinguishing real features from artefacts:
Sample, Instrument or Beam?** (Roberto dos Reis, Northwestern). Solo entry.
Two-page write-up: [`docs/summary.pdf`](docs/summary.pdf) · source: [`summary.md`](summary.md) ·
2-minute video: [`docs/demo.mp4`](docs/demo.mp4).
The video narration is synthetic (macOS text-to-speech); the demo, analysis, code and every
number shown are the author's own.

## The result

Leave-one-out over the 30 labelled series, scored with the organisers' own metric
(macro-F1 over all cases, averaged with macro-F1 over the contested graphene + apoferritin
subset):

| | all | contested | final |
|---|---|---|---|
| published baseline (their rules), same cases | 50.0 | 52.4 | **51.2** |
| our same physics, rules only, no model | 83.3 | 58.3 | 70.8 |
| **ours: 8 features + 1 rule** | 80.0 | 69.0 | **74.5** |

Paired bootstrap over the same 30 cases: **+21.5 points, 95% CI [+2.6, +43.1],
P(ours better) = 99%.**

Every prediction ships with an explanation that *is* the model's own arithmetic: logistic
regression is linear, so the logit decomposes into per-feature terms, and the code asserts
those terms reproduce the model's logit to 1e-6 before printing anything. Below 45%
confidence the demo declines to answer.

## Quickstart

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python app_tem.py                      # opens http://127.0.0.1:7860
```

The demo preloads a dev series — press **analyse** and it answers `beam` at 64%. It runs off
the committed 2 KB model artifact (`models/tem_origin.joblib`), so no training and no dataset
download is needed to try it. Upload your own `.npz` containing `frames` (n, H, W) and
`stage_nm` (n, 2); pixel size and specimen come from the challenge's `cases.csv`.

## Reproduce every number

```bash
python -m src.tem_series      # features, per-class medians, ablation, paired bootstrap
python -m src.tem_model       # leave-one-out 74.5, refusal curve, writes predictions.csv
python -m src.tem_experiment  # the +sig variant we tested and rejected, side by side
python app_tem.py             # demo
```

`src/tem_series` reports the model **before** the drift rule (72.9); `src/tem_model` adds the
1.0 nm rule (74.5) and writes `predictions.csv`. Same features, same folds — the difference
is one physical rule, and it is listed in the ablation table.

## What is in the box

| file | what it is |
|---|---|
| `src/tem_series.py` | the eight physics measurements, calibration of the stage-log sign, scoring, ablation, paired bootstrap |
| `src/tem_model.py` | the classifier, the exact explanation + its runtime guard, `predictions.csv` |
| `src/tem_experiment.py` | rejected variant (`+sig`): one extra feature, measured then declined |
| `app_tem.py` | Gradio demo: verdict, exact evidence, confidence, frame strip |
| `models/tem_origin.joblib` | fitted scaler + classifier (2 KB), used by the demo |
| `predictions.csv` | 90 rows: our answer for every series (the 60 test rows are the submission) |
| `predictions_experiment.csv` | the rejected variant's answers, for comparison only |
| `summary.md` | the write-up source |
| `docs/summary.pdf` | the 2-page PDF submitted to the organisers |
| `docs/demo.mp4` | the 2-minute video (live demo, synthetic narration, validation table) |

`attic/` holds the abandoned first problem (1.11, segmentation): kept for provenance, not
runnable, and not part of this entry — see `attic/README.md`.

**Provenance.** Work on this problem began on 15 December 2026 (IST), before the official
opening session, using the challenge data released on 14 December. The earlier exploration
of problem 1.11 (14 December) was abandoned and is archived under `attic/`; it is not part of
this entry.

## How it works, briefly

Eight numbers a microscopist would describe out loud: unexplained stage drift in nanometres,
residual change after removing the logged motion, whether that change was already present at
frame 1, whether it arrived in one step, total spectral change, whether spectral change grows
with frame index, astigmatism steps, and high-frequency drift with dose. Four of them are
translation-invariant, so the stage log's 0.02 nm readout error cannot fabricate them.

One physical rule sits in front: **more than 1.0 nm of unexplained motion is 50× the readout
error, so it is the microscope, not the specimen.**

The specimen prior comes from the challenge's own documentation (UiO-66 only occurs as
`beam`; Au, Si and SrTiO₃ never do), so no prediction can name a class that material cannot
produce.

## Honest limits

- **30 labelled series.** Leave-one-out on 30 cases is noisy; the marginal 95% CI is
  [41.3, 79.1]. Feature and threshold choices used the same 30 cases, so 74.5 is mildly
  optimistic. Quote the paired interval, not the absolute score.
- **The challenge says its classes are balanced**, so the 60 test rows should be roughly
  20/20/20. Our calls are 15 `instrument` / 26 `beam` / 19 `sample` — a surplus of `beam`
  that matches the `sample`→`beam` failure we document. We report it instead of re-tuning
  against a set we cannot score, and expect the official test score to fall below 74.5.
- **The demo uses the model fitted on all 30 labelled series**, so its confidences are
  in-sample and optimistic (`case-004` shows 0.56 versus 0.44 and an error under
  leave-one-out). Scores in the summary are leave-one-out; the demo is for inspection.
- **One simulator, five frames.** Four of nine features are translation-invariant and pixel
  size as a ninth feature changes nothing, but a simulator signature cannot be ruled out.
  Shape features need at least four frames.

## Data

The challenge dataset (`temview-hackathon2026`, challenge `05-sample-instrument-beam`:
90 series, 5 frames of 112×112, 30 labelled) is **not redistributed here** — 155 MB, and it
belongs to the organisers. Place it at:

```
data/temview-hackathon2026/challenges/05-sample-instrument-beam/
  data/cases.csv  data/dev_labels.csv  data/series/case-0XX.npz  baseline.py  score_origin.py
```

Without `data/` the demo still starts; only the batch tab and the example picker turn off.

## Licence

MIT for the code (see `LICENSE`). The dataset keeps the organisers' terms.

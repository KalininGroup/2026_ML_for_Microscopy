# TEAM ONE — Sample, Instrument or Beam? Telling real change from artefacts in TEM series

**MIC Hackathon 3 — Challenge 1.10** (TEM-view challenge 5). Team: Anders Källberg,
Eduard Duta-Costache, John Tember.

- **Video (2 min):** [`reports/video/explainer.mp4`](reports/video/explainer.mp4)
- **Report (2 pages):** [`docs/Sample_Instrument_Beam_Report.pdf`](docs/Sample_Instrument_Beam_Report.pdf)
- **Answers for the 60 unlabelled recordings:** [`reports/submission.csv`](reports/submission.csv)
- **Walkthrough notebook:** [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb)

**The task.** An electron microscope records five frames of one specimen, 2 s apart, and the image changes. Did the
**sample** change (it only moved as the stage log says), did the **instrument** change (a focus or astigmatism step,
drift the log does not show, a detector defect), or did the **beam** damage the specimen? All data comes from the
TEM-view simulator.

**Our idea.** A microscopist first asks whether a known imaging change, such as a shift or a blur, explains the
difference. We do the same for every pair of frames and look at what is left. The pattern of what is left shows the
cause.

## Headline results

![Test set: your 30 labelled recordings, 5×CV: one row per model, each on the 6 recordings it was tuned without; ours 28 of 30 correct, baseline 17](reports/video/readme/scene_10_result.png)

![Synthetic validation set: 120 recordings never used for tuning, vote of the 5×CV models; ours 113 correct, baseline 56](reports/video/readme/scene_09_synthetic.png)

![Score: test challenge score 87.7 against 51.2; validation macro-F1 94.4 against 42.2](reports/video/readme/scene_11_score.png)

The challenge score is the challenge's own measure: macro-F1 × 100 over all recordings, averaged with the same over
graphene and frozen protein, the two specimens that occur in all three classes.

**Unlabelled (60):** 60 valid rows in [`reports/submission.csv`](reports/submission.csv); 45 are marked "sure", and
the 5×CV models agree on 59.
Columns: `case`, `origin`, `reason`, `first_frame` (counted from 1; instrument faults only), `confidence`, `votes`.

- **Reason:** every answer names what was found: a detector defect, drift missing from the stage log, a focus or
  astigmatism step, a slow change of the specimen, or nothing left to explain.
- **Few false alarms:** we blame the microscope for a real sample 0 of 10 times on the test set and 2 of 46 on
  validation. The baseline does so 4 of 10 and 26 of 46 times.
- **First frame:** we find 35 instrument faults on validation. The kind is right in 30, the first frame in 29. The
  challenge labels do not give the frame, so we can check it on simulated data only.
- **Confidence:** over test and validation, "sure" answers are correct 108 of 112 times and "not sure" answers 33 of
  38. On the 30 test recordings alone the flag does not help (18 of 20 against 10 of 10). Both test errors are frozen
  protein: an instrument fault that we call a real sample, marked "sure" (case-055, case-079).
- **Few frames:** four are enough. With 3, 4 and 5 frames, 93, 111 and 113 of the 120 validation recordings are correct
  (baseline 54, 55, 56). On the test set: 18, 28 and 28 of 30 (baseline 9, 14, 17).
- **What each part adds:** without the beam rule, validation falls from 113 to 79. Without the specimen and dose
  information, it falls to 97, and the test set to 27.
- **Limits:** all data is simulated, so this is a best case. The 60 unlabelled recordings are balanced, but we answer
  23 sample and 17 instrument, so about three instrument faults probably hide among our "sample" answers, most likely
  in frozen protein. A strong change of contrast transfer can look like "no change plus a negative blur" and is then
  missed; a unit test records this.

## Method in brief

![One recording, from frames to answer](docs/figures/one_recording.svg)

The chart follows one recording from frames to answer. Two ideas make it work:

- **What is left is what changed.** The transformation acts on the whole frame in the same way. It can undo an
  imaging change, but it cannot recreate a part of the specimen that changed. Over the 10 pairs, what is left forms a
  pattern: all similar for a real sample, two blocks for an instrument step, a steady fall for beam damage.
- **Only the thresholds are learned.** The measurements and rules come from physics; the thresholds are tuned by
  5-fold cross-validation (5×CV). So every answer traces back to one value and one threshold, and it is "not sure"
  when that value is close to its threshold.
- **Built to be extended.** Each rule is a few lines of code with one readable threshold. A microscopist can tweak a
  threshold or add a rule for a new fault, with their own expertise and without retraining. Simple rules from physics
  should also carry over to new instruments better than a learned classifier; that still has to be shown on real data.

The full method, with the formulas, every rule and how tuning works: [`docs/METHOD.md`](docs/METHOD.md).

## Fresh-clone installation

Tested on macOS (arm64); the lockfiles also cover Linux and Windows. Everything is pinned: `uv.lock` (Python 3.15) for the method and notebook,
`scripts/video/pixi.lock` for the video. The challenge data, the reference baseline and our 720 synthetic recordings
are in the repository, so nothing else needs downloading.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # uv; on Windows: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/TEAM-ONE-AI/tem-sample-instrument-beam-classifier.git
cd tem-sample-instrument-beam-classifier
uv sync --all-groups
```

## End-to-end reproduction

```bash
# 1. Tests
uv run pytest

# 2. Answers for all 90 challenge recordings -> reports/submission.csv (the 60), predictions.csv, verdicts.csv
uv run python -m scripts.run                  # add --measure to measure all frames again first (1 min)

# 3. Re-tune the 5 cross-validated models -> config/cv/ (5 min)
uv run python -m scripts.cv

# 4. Every number and chart in the video and the report -> reports/reproduced/
uv run python -m scripts.reproduce
uv run python -m scripts.submission_page      # page of the 60 answers and every model's vote
uv run python -m scripts.report_figures       # the two report figures -> docs/figures/

# 5. The walkthrough
uv run jupyter lab notebooks/walkthrough.ipynb
```

Use the models from Python:

```python
from origin.data import challenge, score
from origin.model import Ensemble

models = Ensemble.load("config/cv")                 # the 5 cross-validated models
test = challenge().labelled()                       # the 30 labelled recordings, with measured evidence
table = models.predict(test.evidence, test.cases)   # pandas: answer, reason, first frame, sure, every rule's value
print(score(table["origin"].to_dict(), test))       # correct, macro-F1, challenge score
```

Optional, to simulate more recordings like ours:

```bash
# needs the TEM-view simulator at the commit in data/starter-kit/TEMVIEW_COMMIT
git clone https://github.com/Advanced-EM/TEM-view ../TEM-view
TEMVIEW_ROOT=../TEM-view uv run --group simulator python -m scripts.practice data/new 25 30   # seed 25, 30 recordings
```

## Repository layout

- `docs/` — the detailed method (`METHOD.md`), the 2-page TEAM ONE scientific report (`Sample_Instrument_Beam_Report.pdf` and LaTeX source `report.tex`),
  its figures, fonts and logo, and the flowcharts
- `src/origin/` — the method (`parametric.py`: the named transformation per pair; `frames.py`, `filters.py`, `restore.py`, `lattice.py`, `evidence.py`, `decide.py`,
  `model.py`, `data.py`)
- `config/` — the measuring settings and one model tuned on the 600 simulated recordings (`config.toml`, used in the
  notebook),
  the hand-set starting thresholds (`config-start.toml`) and the 5 tuned
  models (`cv/`)
- `scripts/` — run, measure, cv, tune, practice (simulate), reproduce, submission page, report figures; `video/`
  (Manim source and its pixi environment); `experiments/`
- `reports/` — `submission.csv` (the answers for the 60 unlabelled recordings), `predictions.csv` (all 90), `verdicts.csv`, measured
  evidence, `run_record.json` (versions and checksums), `reproduced/` (numbers and charts), `video/`
- `data/` — the challenge kit (`starter-kit/`) and our 720 simulated recordings with labels (`synthetic/`)
- `tests/` — unit tests
- `notebooks/walkthrough.ipynb` — the whole method, step by step

## Credits

Data, reference baseline, scorer and the simulator TEM-view: Roberto dos Reis, TEM-view hackathon kit (licence in
`data/starter-kit/LICENSE.md`). Our code was written with the help of Claude.

**License:** our code is under the MIT License ([`LICENSE`](LICENSE)). The challenge kit in `data/starter-kit/`
keeps its own licence.

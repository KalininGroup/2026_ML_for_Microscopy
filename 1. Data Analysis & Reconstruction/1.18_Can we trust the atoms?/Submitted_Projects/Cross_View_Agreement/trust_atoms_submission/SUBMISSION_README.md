# Can we trust the atoms? Submission package

**ML for Microscopy Hackathon 3, challenge 1.18.** Author: Hossein Moheb (TU Darmstadt).

This package holds the frozen project (freeze v4, `FREEZE_MANIFEST.json`, SHA-256
`bc48798089c99f53e80d76dc8cfe73ebaa6a6d489e058f02bfc7997b2cf7e651`) in portable form.

* Every scientific file is a byte-identical copy of the frozen project.
* Nothing was recomputed, edited or re-tuned for packaging.
* The only additions are the files listed under *Added for the submission*.

## Start here

| What | Where |
|---|---|
| 2-page scientific summary (PDF) | `deliverables/Scientific_Summary.pdf` |
| Video slides, editable PowerPoint with speaker notes (8 slides) | `deliverables/Presentation_2min.pptx` |
| Slide-by-slide narration script | `deliverables/NARRATION.md` |
| 2-minute video (MP4, 1:58, AI-generated narration, burned-in subtitles) | `Presentation_2min.mp4`, distributed next to this package; subtitles also as `deliverables/Presentation_2min.srt` |
| Supplementary one-page addendum: post-freeze Wei benchmark check | `deliverables/Supplementary_Wei_Addendum.pdf` (full package: `trust_atoms_wei_supplement.zip`) |
| Executed notebook (tables, figures, checks) | `notebooks/submission.ipynb` |
| Full project documentation | `README.md` |
| Full scientific write-up | `SCIENTIFIC_SUMMARY.md` |
| Main figures (PNG 300 dpi + PDF) | `outputs/figures/` (Fig. 1–3), `outputs/figures_supplementary/` (Fig. S1) |
| Result tables | `outputs/summary_tables.md`, `outputs/supplementary_tables.md`, `outputs/tables/` |

`README.md` was written for the original working directory, called `michack3`, and the author's
interpreter path. In this package, run every command from **this directory** (the package root)
with any Python 3.13 environment that has the versions in `requirements.txt`.

## Reading the results

* **Primary evidence.** The synthetic results are the primary evidence: the grouped synthetic test set and the
  held-out synthetic replication.
* **Experimental results are exploratory.** The starter rules reserve the 10 experimental images for evaluation,
  but they had been explored before the method was frozen (see `README.md` § *Declared data, training and tuning*),
  so they are not an independent test.
* **Post-freeze Wei check (supplementary).** After the freeze, the frozen method was run once on the independent
  Wei experimental benchmark under a protocol hashed before the data were imported. The detector transfers poorly
  there, and Agreement tracks image F1 but is not distinguishable from the official confidence. See
  `deliverables/Supplementary_Wei_Addendum.pdf`. This check changed no frozen file or result; the statement in
  `README.md` that the Wei benchmark was not used describes freeze v4 and remains true for it.
* **Terminology.** The frozen project documents (`SCIENTIFIC_SUMMARY.md`, `PRESENTATION.md`, the
  notebook and figure legends) call the Combined score and the replication protocol "pre-registered". This means
  pre-specified and frozen in hashed files before the relevant evaluation. No external preregistration exists. The
  submission deliverables therefore say "pre-specified and frozen".

## How the package covers the challenge's "What to submit" list

| Requirement (starter README) | Where it is answered |
|---|---|
| 1. Runnable method and environment instructions; declared external training data and models | `src/trust_atoms/`, `scripts/`, `config/frozen_config.json`, `requirements.txt`. `README.md` § *Declared data, training and tuning*: no training, no learned models, no external data beyond ParticleLocSeg. |
| 2. Prediction CSVs in the contract format (`image_id,x,y,confidence,image_confidence`) | `outputs/{synthetic_test,experimental}/methods/<method>/predictions.csv` (all fusion candidates) and `outputs/{synthetic_test,experimental}/final/<ranking>/predictions.csv` (the final Gaussian-only predictions with each image-confidence ranking); validation candidates are in `outputs/validation/methods/` |
| 3. Full-coverage results plus reliability vs coverage, including failures | `official_eval/{summary.json,per_image.csv,selective.csv}` next to each predictions file; `outputs/final_results.json`; `outputs/summary_tables.md`; Fig. 2; replication in `outputs/replication/replication_results.json` and Fig. S1 |
| 4. Figure with original/enhanced images, references, predictions and unreliable regions, plus a failure discussion | Fig. 3 (`outputs/figures/fig3_spatial_reliability.*`); failure discussion in `SCIENTIFIC_SUMMARY.md` and the PDF |
| 5. Short interpretation | `deliverables/Scientific_Summary.pdf`, `SCIENTIFIC_SUMMARY.md` § Interpretation and Limitations |

## Included data vs external data

| Item | In the core package? | Needed for |
|---|---|---|
| Prepared NPZ images: experimental (10), synthetic ladder scenes 0–29 (360) | **yes**: `data/prepared/experimental`, `data/prepared/ladder-30` | Path B (core), tests |
| Replication NPZ images, scenes 30–499 (5640) | **no**: in the separate **replication supplement** (76 MB of the 456 MB supplement) | Path B with `--include-replication` only |
| Replication method/final prediction CSVs, view predictions (380 MB) | **no**: in the replication supplement | Inspecting per-method replication predictions; the comparison step of `--include-replication` |
| Replication summaries (`replication_results.json`, `per_image_final.csv`) | **yes** | Path A (notebook, Fig. S1), the summary |
| Original ParticleLocSeg pickles (`experimental_test_set.pkl`, `simulated_SSIM_test_set.pkl`) | **no, external** | Only to regenerate the NPZ files from scratch: experimental images and scenes 0–29 with `scripts/convert_isolated.py`, replication scenes 30–499 with `scripts/safe_pickle_parse.py`. Expected NPZ hashes are in `data/dataset_hashes.csv` |
| Official starter code (`DL4EM/michack3-trustworthy-atoms` @ `cd3a2869c19a`, MIT) | **yes**: `starter/` (working tree, without `.git`) | Detector, matcher and evaluator for every path |

The original pickles come from Zenodo record [10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716)
(CC BY 4.0). They are not redistributed here. Do not open them with ordinary `pickle.load`. The
project used two separate conversion routes:

* **Experimental images and synthetic scenes 0–29.** These were converted once by `scripts/convert_isolated.py`, which
  calls the starter's allowlisted `RestrictedUnpickler` (`find_class` allowlist). The script adds two guards: a
  static opcode pre-scan that checks every pickle global before any unpickling, and an in-process Python audit hook.
  It is not an operating-system sandbox.
* **Replication scenes 30–499.** These were extracted by `scripts/safe_pickle_parse.py`, a separate data-only
  parser. It interprets the opcode stream symbolically and never calls a pickled callable.

Details are in `README.md` § *Security notes*.

## Environment

Python 3.13.14 on Windows 11 x64 produced every frozen result. Exact package versions are in
`requirements.txt`:

* core: numpy 2.3.4, scipy 1.16.2, pandas 2.3.3, matplotlib 3.10.7;
* notebook: nbformat, nbclient, ipykernel, jupyter_client.

Use `-I -B` (isolated mode, no bytecode) as in all frozen runs. Below, `python` stands for the
interpreter of such an environment.

## Reproduction (run from this directory)

1. **Integrity check** (seconds): verifies every package file and every freeze-v4 file.
   ```powershell
   python -I -B verify_package.py
   ```
2. **Unit tests** (seconds, 14 tests).
   ```powershell
   python -I -B tests\run_tests.py
   ```
3. **Path A**, cached results → notebook, tables and figures (~1 min). Writing to a new file
   keeps the frozen notebook unchanged. Regenerated Figures 1–3 go to `outputs/notebook_figures/`
   and are checked to be byte-identical to `outputs/figures/`.
   ```powershell
   python -I -B scripts\build_notebook.py --nb-out reproduction\notebook_rerun.ipynb
   ```
4. **Path B**, independent recomputation from the NPZ data with exact comparison (~1 min). This
   recomputes validation selection, synthetic test and experimental results; the exit code is 0
   only on PASS.
   ```powershell
   python -I -B scripts\reproduce_all.py --out reproduction\my_run
   ```
5. **Path B including the replication** (~5 min). Extract the supplement first, so its
   `data/` and `outputs/` folders merge into this directory.
   ```powershell
   Expand-Archive <path to>\trust_atoms_replication_supplement.zip -DestinationPath .
   ```
   ```powershell
   python -I -B verify_package.py --supplement
   ```
   ```powershell
   python -I -B scripts\reproduce_all.py --out reproduction\my_full_run --include-replication
   ```

## Supplements

| Package | How it attaches | Contents |
|---|---|---|
| `trust_atoms_replication_supplement.zip` | Extract **into** this directory (step 5 above); its `data/` and `outputs/` merge with this package | Replication NPZ images and per-method replication predictions |
| `trust_atoms_wei_supplement.zip` | Extract **next to** this directory (both folders side by side); it reads the frozen code from `trust_atoms_submission/` | Post-freeze Wei protocol, scripts, logs, outputs and the one-page addendum; reproduction steps in its `WEI_SUPPLEMENT_README.md` |

The reference report of the author's full Path B run is `reproduction/full_check/reproduction_report.json`
(status PASS, replication included). The packaging verification log is in
`deliverables/PACKAGE_VERIFICATION.md`.

## Deliberately excluded

* Original pickles and the parent folder's model weights (`*.pth`, `*.tar`); none were ever loaded.
* `starter/.git`; the starter commit is recorded in `FREEZE_MANIFEST.json` and `config/frozen_config.json`.
* Full Path B output trees (`reproduction/full_check/` except its report): duplicates that Path B regenerates.
* `outputs/notebook_figures/`: duplicates that Path A regenerates.
* Internal working notes (`CLAUDE_HANDOFF.md`, `REVIEW_BRIEF.md`), the internal Codex audit folder and agent logs.
  The scientific content of the audit corrections is already in `README.md` and `SCIENTIFIC_SUMMARY.md`.
* `__pycache__` and notebook checkpoints.

Because the two internal notes are listed in freeze v4 but not shipped,
`scripts/make_freeze_manifest.py --verify` reports them missing in this package. Use
`verify_package.py`, which checks the other 116 freeze-v4 files byte for byte.

## Added for the submission (not part of freeze v4)

`SUBMISSION_README.md`, `requirements.txt`, `verify_package.py`, `PACKAGE_MANIFEST.json`, and
`deliverables/` (PDF, PPTX, narration, video subtitles, Wei addendum, verification log).

## AI-generated narration (disclosure)

The narration of the 2-minute video is an AI-generated synthetic voice reading the script in
`deliverables/NARRATION.md`; a note on every video frame says so. It was produced locally with Piper, an open-source neural text-to-speech system
(piper-tts 1.9.2, voice `en_US-ryan-high` from the rhasspy/piper-voices collection). No paid or online
speech service was used. According to its model card, the voice was trained on the RyanSpeech dataset
(https://www.kaggle.com/datasets/roholazandie/ryanspeech, CC BY-NC-SA 4.0); it is used here only for this
non-commercial academic submission. The subtitles are burned into the video and are
also provided as `deliverables/Presentation_2min.srt`.

## Licence and attribution

* **Data.** ParticleLocSeg: H. Eliasson, "Model Weights and Data", Zenodo 2024,
  doi:10.5281/zenodo.10887716, CC BY 4.0. Associated paper: H. Eliasson and R. Erni,
  *npj Computational Materials* (2024), doi:10.1038/s41524-024-01360-0. The NPZ files and outputs
  here are derivatives of that data; the changes are listed in `README.md` § *Data licence and
  attribution*.
* **Code.** The starter code is MIT. No licence has been chosen yet for this project's own code.

# 202612 AFM Hackathon — SPM Tip Degradation Detection

**Challenge 3.10:** *SPM Tip Degradation Detection* (Mohtadin Hashemi)  
**Goal:** Develop an online (streaming) algorithm that detects SPM/AFM tip degradation using the minimum number of scan lines—without requiring the full image—and reconstructs the tip–sample contact model accounting for tip degradation.

---

## Participant Quickstart (Windows, Linux & macOS)

The entire simulator, gated line-by-line streamer, evaluation harness, and starter notebook are pure cross-platform Python (`3.10+`) and run identically on **Windows, Linux, and macOS**.

### 1. Set up the participant environment

Extract the ZIP and run the setup command in that folder with an internet connection.

| Platform | Setup command | Start JupyterLab after setup |
| --- | --- | --- |
| Windows x64 (Command Prompt) | `setup_env.cmd` | `setup_env.cmd python -m jupyterlab starter/quickstart_challenge_3_10.ipynb` |
| Linux x86-64 or ARM64, macOS Intel or Apple Silicon | `sh setup_env.sh` | `sh setup_env.sh python -m jupyterlab starter/quickstart_challenge_3_10.ipynb` |

Setup downloads micromamba **2.3.3-0** using wget. On systems without wget, it uses curl on Unix or Windows PowerShell's built-in downloader. It verifies the executable's SHA-256, installs the exact CPython **3.12.16** build listed in `runtime-locks/` for your platform, and installs the hash-locked wheels in `requirements.txt`. The Linux locks target glibc 2.28 or newer. The macOS wheel selection targets macOS 14 or newer.

The environment lives under `.afm-runtime/afm-challenge-310` in the extracted folder. Running setup again recreates that environment. To run a command in it, pass the command to the launcher as shown above.

### 2. Run the blind-test quickstart notebook

From the extracted **blind-test** package (`challenge_3_10_participants_blind_test.zip`), run the setup command in section 1 once. Then open the notebook from that same folder using the launcher. This starts JupyterLab with the package's pinned Python.

| Platform | Launch the blind-test notebook |
| --- | --- |
| Windows (Command Prompt) | `setup_env.cmd python -m jupyterlab starter/quickstart_blind_test.ipynb` |
| Linux or macOS | `sh setup_env.sh python -m jupyterlab starter/quickstart_blind_test.ipynb` |

In JupyterLab, choose **Run → Run All Cells**. The first cell prints the Python version (expected `3.12.16`) and the extracted package path. The notebook streams the first blinded scan line by line, plots the baseline detector’s degradation probability, and shows the trace height image after 256, 512, and 1,024 lines. A separate practice example streams a 0° scan and a 90° perpendicular rescan of the same simulated surface. The final cell prints predictions for three scans and removes its temporary CSV when the cell finishes.

For a submission covering all 50 scans, follow the `blind_submit.py` instructions in `BLIND_TEST_README.md` to save `predictions.csv`.

### 3. Run the verification suite

Run `setup_env.cmd python -m unittest discover -s code/tests` on Windows or `sh setup_env.sh python -m unittest discover -s code/tests` on Linux or macOS.

### 4. Stream, Calibrate & Score a Detector via CLI

On Windows, replace `sh setup_env.sh` with `setup_env.cmd` and enter each command on one line.

```bash
# Stream public practice containers (train and val) with the baseline detector
sh setup_env.sh python code/evaluation/score.py run \
  --detector evaluation.baseline:BaselineDetector \
  --manifest data/gated/train/manifest.json --scans data/gated/train \
  --out runs/pred_train --workers 1

sh setup_env.sh python code/evaluation/score.py run \
  --detector evaluation.baseline:BaselineDetector \
  --manifest data/gated/val/manifest.json --scans data/gated/val \
  --out runs/pred_val --workers 1

# Calibrate threshold tau at FAR <= 5% on pooled train + val clean scans (D-016)
sh setup_env.sh python code/evaluation/score.py calibrate \
  --labels data/release/train/manifest_train.json --pred runs/pred_train \
  --labels data/release/val/manifest_val.json --pred runs/pred_val

# Score validation predictions against public validation ground truth
sh setup_env.sh python code/evaluation/score.py score \
  --pred runs/pred_val \
  --labels data/release/val/manifest_val.json \
  --truth data/release/val \
  --tau 0.5000257179162494
```

See [CHALLENGE.md](CHALLENGE.md), `workstreams/WP1_challenge_spec/SPEC_challenge_3_10.md` (not in this checkout) for the full detector API and scoring formulas.

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `README.md` | Cross-platform setup, participant quickstart, and repository map |
| `requirements.txt` | Full cross-platform Python dependencies (including `tifffile` and `cryptography`) |
| `starter/quickstart_challenge_3_10.ipynb` | Minimal working Jupyter notebook for full/gated-only branches (digital twin, gated streamer, CLI scoring) |
| `starter/quickstart_blind_test.ipynb` | Minimal working Jupyter notebook for the blinded test branch (`.afmr` streaming + `blind_submit.py` CLI) |
| `CHALLENGE.md` | Canonical hackathon challenge description (Challenge 3.10, Frozen v1.0) |
| `NOTATION.md` | Canonical symbols, units, coordinate conventions, and dataset schema |
| `code/simulator/` | Promoted WP2 SPM digital twin (`surfaces.py`, `tips.py`, `twin.py`, $90^\circ$ rescan) |
| `code/evaluation/` | Promoted WP4 causal harness, `AFMROW01` gated streamer, baseline & scorer |
| `code/tests/` | Full unit-test suite (94 tests) + deliberate-break negative controls |
| `data/gated/` | Per-line encrypted/obfuscated `.afmr` containers (`train`, `val`) + manifests; the blind test scans are distributed only in the blind-test package |
| `data/release/` | Public `train` and `val` ground-truth archives + manifests (organizer test truth excluded from participant release) |
| `release/` | Three-branch participant release builder (`build_participant_package.py`) and organizer CSV grader (`grade_blind_csv.py`) |
| `workstreams/` | Promoted technical specs, physics notes, and independent reviews (`WP1`–`WP4`) |

---

## Release Branches (`release/`)

Run `python release/build_participant_package.py` to build and sanitize-audit the two distributed branches, gated-only and blind-test (or pass `--gated-only` / `--branch {gated-only,blind-test}`). The full branch is **not** distributed and is built only when the PI specifically asks for it, with `--branch full` (`D-018`):

1. **Participant development branch (`--gated-only` → `release/challenge_3_10_participants_gated_only.zip`):** 150 training and 50 validation scans as gated `.afmr` containers with their label manifests, the simulator, scoring CLI, and starter notebook. It contains nothing from the blind test: no test containers, no test manifest, and no organizer grading note.
2. **Full branch (`--branch full` only → `release/challenge_3_10_participants_full.zip`):** The development branch plus `data/release/{train,val}/*.npz` ground-truth arrays. Not built by default and not distributed.
3. **Blinded test branch (`--branch blind-test` → `release/challenge_3_10_participants_blind_test.zip`, ~420 MB):** Closest to real AFM operation — contains only the 50 test `.afmr` scans renamed to opaque random hex IDs in shuffled order, stripped of `sample_source`, `sample_category`, scoring functions (`metrics.py`, `score.py`), simulator, and train/val manifests. Participants stream scans with `code/evaluation/blind_submit.py` and return `predictions.csv`, which organizers grade via `python release/grade_blind_csv.py --csv predictions.csv --key data/release/organizer/blind_test_key.json`.

*(Organizers & contributors: see `CLAUDE.md`, `PLAN.md`, `queue.md`, `DECISIONS.md`, `CLAIMS.md`, `DATA_NEEDS.md`, and `agents/PROMPTS.md` for project governance.)*

# Project context

Team notes: the event, the challenge, the architecture and our conventions.

## Event

- Machine Learning for Microscopy Hackathon 3, 15 to 17 December 2026, hybrid.
- Kickoff Tue 15 Dec 15:00 Belgrade (9:00 EST). Hacking starts 16:30.
- Final deadline: Thu 17 Dec 23:59 EST, which is Fri 18 Dec 05:59 Belgrade.
- Our own target: submit by Fri 02:00 Belgrade.
- Submission: a video of about 2 minutes, a 1 to 2 page summary (Google Docs), and the code (GitHub link or shared folder). The organizers said the procedure will be updated, so check https://kaliningroup.github.io/mic_hackathon_3/agenda/ on Thursday.

## Challenge: 3.23, SEM 3D surfaces (HU Berlin: Christoph Koch, Manish Kumar, Meng Zhao)

- Spec: https://github.com/christophys/MLM3_Challenges/tree/main/sem_3d_surface . The spec wins over this file. Contacts are on the Miro card.
- Work on a virtual ZEISS GeminiSEM 500. Everything is driven through the SmartSEM calls on a session object `s` (`open_session(task, seed)`).
- **S2:** image a rough specimen in focus everywhere at the target resolution, and recover the height map from the focus. Depth of field is smaller than the relief, so one frame is never enough. The aperture must stay at 20 µm or larger, or the run scores 0.
- **S3:** reconstruct a 3D model (PLY, OBJ or STL, in µm) of fully 3D specimens from tilt series (stage tilt -4 to 70 degrees, rotation).
- Optional: the 4-segment backscatter detector after calibrating its hidden segment gains.

| Task | Specimen | Setting |
|---|---|---|
| S2-a | tin balls | 15 kV, 40 000x, target 25 nm |
| S2-b | tin balls | 5 kV, 80 000x, target 15 nm |
| S2-c | silk paper | 15 kV, 5 000x, target 200 nm |
| S2-d | silk paper | 5 kV, 20 000x, target 50 nm |
| S3-a | SiO2 spheres | 2 µm region |
| S3-b | MgO cubes | 25 µm region |
| S3-c | Al2O3 fracture surface | 10 µm region |
| S3-d | pollen-like particles | 3 µm region |

- **S2 score:** in-focus fraction x 1/(1 + height RMS error / 100 nm) x 1/(1 + t / 600 s), mean over S2-a to S2-d. `t` is instrument time. Check with `mlm3.sem.score.score_s2`.
- **S3 score:** F-score of the model against the true surface seen from tilts 0 to 60 degrees (precision and recall within 15 to 150 nm, after the best translation) x 1/(1 + t / 1800 s). Check with `mlm3.sem.score.score_s3`.
- Every extra frame costs instrument time, which costs score. Choosing how many frames to take is part of the problem.
- Training data comes from the virtual microscope. Every seed is a new reproducible sample. `last_truth(twin)` gives the true height per pixel on practice seeds.

## Approach

1. S2 first. Take a focus stack (frames at several working distances), pick the sharpest frame per pixel, and use its working distance as height. Refine between frames. Decide how many frames are worth their time cost.
2. Where the classical method fails, train a small model on microscope-collected data with truth.
3. S3 next. Baseline: turn the S2 height map into a mesh (`heightmap_mesh`) and score it. Then add tilt series (multi-view stereo or structure from motion). Calibrated 4-segment detector shape from shading comes last.
4. The web app takes a saved set of frames and shows the result: all-in-focus image, height map, 3D model.

Out of scope for now: real microscope, detector gain calibration, anything not needed for score, paper or demo.

## Paper

We want a paper even if we do not place. So from the first hour:

- Log every experiment in `docs/EXPERIMENTS.md`: date, who, task, method, seeds, score, instrument time, notes.
- Develop on practice seeds. Report final numbers on seeds we never tuned on.
- Keep code and settings reproducible. Report failures and negative results too.
- Nemanja owns the outline. First-timers draft sections from the experiment log.

## Setup outside this repo

Clone these next to this repo, not inside it. Task S3 needs a branch of EDMORE until its pull request is merged (if the checkout line fails because the branch is gone, skip it).

```sh
git clone https://github.com/christophys/MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE
git -C EDMORE checkout sem-3d-specimens
export EDMORE=$PWD/EDMORE
pip install -r MLM3_Challenges/requirements.txt
playwright install chromium
```

On Windows PowerShell, set the variable with `$env:EDMORE = "$PWD\EDMORE"`.

Two ways to run the microscope, same commands in both:

- Option B (backup, no server): `open_session("S2-a", seed=3, prefer="harness")`. Use this to get started.
- Option A (default): start the SEM twin first with `python -m sem_twin` inside `EDMORE/vendor/sem-twin`, or from the EDMORE app.

**Smoke test (everyone, first 30 minutes):** open `MLM3_Challenges/sem_3d_surface/example.ipynb`, choose task S2-a, and run it. A frame appears and a score prints. Post `DONE smoke test` or `BLOCKED` with the error in Slack.

## Ownership

| Area | Folders | Agent role | People |
|---|---|---|---|
| Data collection | `acquisition/` | `acquisition` | 1 coder + 1 first-timer |
| Reconstruction | `reconstruction/` | `reconstruction` | strongest coder + 1 first-timer |
| Web app | `client/`, `server/` | `frontend` | 1 coder + 1 first-timer |
| Review and merge | whole repo (review only) | `reviewer-merger` | Nemanja |

Data sets and large files are not in git. They live in the shared Drive folder.

The acquisition pair is the critical path: reconstruction needs data on day 1. Acquisition hands over a small first focus stack within the first hours, even if it is ugly.

Summary and video: first-timers draft in the shared Drive, everyone checks.

## Timeline (Belgrade)

| By | Goal |
|---|---|
| Tue 19:00 | Everyone ran the smoke test. First small focus stack saved to Drive in the agreed format |
| Tue 24:00 | S2 baseline scored above 0 |
| Wed 14:00 | S2 tuned on all four tasks. S3 baseline mesh from the height map is scored |
| Wed 20:00 | Web app shows real results. First tilt-series reconstruction scored |
| Thu 14:00 | Feature freeze |
| Thu 20:00 | Final runs, numbers and video recorded |
| Fri 02:00 | Submitted |

## Conventions

- Branches: `<name>/<short-topic>`.
- Commits: small, imperative, one change each.
- Units and formats: see `INTERFACES.md`.
- No secrets, tokens, personal data or large files in the repo.

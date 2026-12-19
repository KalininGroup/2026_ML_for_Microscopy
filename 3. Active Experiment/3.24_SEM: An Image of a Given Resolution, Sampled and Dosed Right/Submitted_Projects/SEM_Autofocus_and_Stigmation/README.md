# Perturb · Fit · Expose: model-based SEM setup for MIC Challenge 3.24

We set up a simulated scanning electron microscope (SEM) by nudging it by known amounts, fitting a physical probe model to how the images change, and planning the dose from the Rose criterion. No focus sweeps and no trial exposures.

**Submitted solver:** `rose_adaptive` ([sem_s1/solvers/rose_adaptive.py](sem_s1/solvers/rose_adaptive.py)) · **Two-page summary:** [MIC-challenge-3-24_Report.pdf](MIC-challenge-3-24_Report.pdf) · **Video (2 min, subtitles):** [docs/video/MIC-challenge-3-24_Video.mp4](docs/video/MIC-challenge-3-24_Video.mp4) · **Check it yourself:** [Test it yourself](#test-it-yourself) · **Added after submission, before the hackathon deadline:** [the same method on the EDMORE twin server (option A)](#option-a-added-after-submission-before-the-hackathon-deadline)

Everything here runs on the challenge's **digital twin**: a simulator of a ZEISS GeminiSEM 500 that answers the same SmartSEM remote-control calls as the real instrument. Nothing has been tested on a real microscope.

## The problem

Every SEM session starts the same way. The operator focuses, corrects astigmatism with the stigmator, and then picks probe current, dwell time and pixel size. This is done by hand, or by slow focus sweeps and trial exposures that cost time and put dose on the specimen.

Challenge 3.24 asks a program to do this alone. Each run starts at an unknown focus with unknown astigmatism. The program must deliver one final image of gold particles on carbon that meets three targets:

| Target | Pass condition | Values |
|:--|:--|:--|
| Resolution | probe diameter d50 ≤ d_target | S1-a: 2 nm at 15 kV · S1-b: 4 nm at 5 kV · S1-c: 10 nm at 15 kV |
| Sampling | 2-3 pixels per d_target (pixel between d_target/3 and d_target/2) | |
| Signal | contrast-to-noise ratio CNR ≥ 5 (gold against carbon, per pixel) | |

Terms:
- **Working distance (WD):** the objective lens setting that sets the focal plane. Changing WD is how an SEM focuses.
- **Astigmatism (two-fold, A1):** the probe focuses at two different WD in two perpendicular directions, so blur is stretched along one direction.
- **Stigmator:** the two-axis corrector (`AP_STIG_X/Y`, in %) that cancels astigmatism.
- **d50:** the diameter of the probe that contains 50 % of the beam current, at the specimen, including defocus and astigmatism.
- **Dwell time:** time the beam stays on one pixel. Probe current × dwell time / e = electrons per pixel.
- **Scan rate:** SmartSEM's speed setting 0-15. Each step doubles the dwell time (62 ns at rate 0, 1.64 ms at rate 15).
- **CNR:** feature contrast divided by the noise per pixel.

**Score** (from the official harness): a run that meets all three targets scores 1/(1 + t/60 s), where t is the simulated instrument time from the start, all focus images included. A failing run scores 0.

**Why the targets fight each other.** A finer probe needs good focus and stigmation, and each check costs images and time. CNR grows with the square root of electrons per pixel, so more signal needs more current or more dwell. More current enlarges the probe. More dwell costs time. Smaller pixels cost more pixels, or more magnification on the same pixel count. Saving 0.1 s raises the score by only about 0.0016, but one failed run costs a whole run's score. So margins come first.

## How it works

![Schematic: four stages, each with simulated images from one run (S1-a, seed 0, profile A). Perturb: two images 1.2 µm apart in focus. Fit: their power spectra, fitted by a probe model. Correct: focus and stigmator set from the fit. Expose: final image, dose from the Rose criterion. Bottom: results of profiles A and B.](docs/figures/overview.png)

*Takeaway: four focus images and one model fit replace a focus sweep. Images are simulated by the digital twin (S1-a, seed 0, profile A).*

The controller never searches. It changes the instrument by **known** amounts and fits a physical model to how the image responds.

1. **Perturb.** Take image pairs at known WD offsets: a coarse pair at ±6 µm (20 nm pixels), then a fine pair at ±0.6 µm (3-4 nm pixels). Each pair has the same unknown specimen but a known defocus difference. This is **phase diversity**: the known difference separates blur caused by the beam from structure that belongs to the specimen.
   *Measures:* how blur changes with WD. *Pins down:* where best focus is.
2. **Fit.** SEM imaging is incoherent: the image is the specimen signal blurred by the probe. So the **OTF** (optical transfer function, how strongly the probe passes detail of each spatial frequency k) is the Fourier transform of the probe profile. We fit each image's power spectrum, per direction φ, as specimen spectrum × |H(k, φ)|², with a disc-shaped defocused probe:
   |H(k, φ)|² = [jinc(2π k α ρ(φ)) · exp(-2π² s₀² k²)]².
   Here α is the beam convergence semi-angle, ρ(φ) the defocus in direction φ (set by focus error z and astigmatism A1), s₀ a small fixed residual blur, and jinc the transfer function of a uniform disc. The unknown specimen spectrum is common to both images and drops out. A maximum-likelihood fit returns the focus error, A1 (x and y) and their standard errors ([sem_s1/analytical/model.py](sem_s1/analytical/model.py)).
   *Measures:* power spectra of the pair. *Pins down:* focus, A1 and their uncertainty.
   **Guard:** if the coarse and fine focus disagree by more than 0.45 µm, |A1| > 0.70 µm, or a standard error is too large, the controller takes one more pair at ±0.35 µm and refits. This happened in 30 % of held-out runs (profile A).
3. **Correct.** Set WD to the fitted focus. Make one stigmator step from the inverse of the stigmator response matrix (µm of A1 per % of stigmator). After the probe current changes, apply a small predicted refocus for spherical aberration.
   *Measures:* nothing new. *Uses:* the fit and the profile's stigmator matrix.
4. **Expose.** The **Rose criterion** (Albert Rose, 1948; not to be confused with the electron optician Harald Rose): with shot noise, a pixel that receives n electrons fluctuates by √n, so CNR = K·√n. K is a contrast constant of specimen and detector, fixed per task. For CNR ≥ 5 with a 20 % margin, n = (6/K)². The current needed at dwell t is n·e/t. The controller picks the fastest scan rate whose current stays inside the profile's limit, sets the current, reads it back, and lengthens the dwell if the readback is low. Pixel = d_target/2.4, inside the allowed d_target/3 to d_target/2.
   *Measures:* the probe current readback. *Pins down:* dwell time and scan rate.

![Five simulated images from one run. Coarse pair at WD -6 and +6 µm, 20 nm pixels: heavily blurred. Fine pair at -0.6 and +0.6 µm, 3 nm pixels: particles visible, blur stretched in different directions. Final S1-a frame at 0.8 nm pixels: sharp gold particles on carbon.](docs/figures/micrographs.png)

*Takeaway: the controller sees only these five images (S1-a, seed 0, profile A, simulated by the digital twin). The fine pair is blurred differently in different directions; that difference is the astigmatism signal.*

![Matrix of acquisition steps against parameters. Coarse pair: focus. Fine pair: focus, astigmatism, fit uncertainty. Guard pair (if the fit is unreliable): refines all three. Stigmator check (profile B, large A1): refines focus and astigmatism. Current readback: probe current and dwell, and the focus shift after the current change. Final frame: the scored image.](docs/figures/measurement_map.png)

*Takeaway: every image the controller takes has one job, and each parameter comes from a named measurement.*

One full run (S1-a, seed 0, profile A) is 32 SmartSEM calls and 1.025 s of simulated time. [docs/video/call_log.txt](docs/video/call_log.txt) lists every call, its value and the twin's answer.

**Two instrument profiles.** A **profile** is one YAML file with every tool-specific number: current limits, scan timing, stigmator matrix, convergence angle. The same code runs with either one.
- **A, twin** ([gemini500_twin.yaml](sem_s1/config/gemini500_twin.yaml)): probe current up to 30 nA (our cap; the in-process harness allows more). Reads twin-only values (`AP_TWIN_ALPHA`, `AP_TWIN_CS`, `AP_PROBE_SIZE`).
- **B, real-tool currents, twin optics** ([gemini500_real.yaml](sem_s1/config/gemini500_real.yaml)): only the currents measured on the real GeminiSEM 500 (8.67 nA at 15 kV, 5.06 nA at 5 kV). Convergence angle and stigmator matrix measured by `sem_s1.calibrate` on twin images. No twin-only readbacks. One stigmator verification pair when |A1| > 0.4 µm.

## Results

A **seed** fixes one random instrument state (start focus, astigmatism, specimen). Seeds 0-69 were used to tune; seeds 70-199 are **held out**, meaning they were not used to choose settings (two exceptions below). S1-a and S1-c share the instrument state of each seed. Source: `python docs/results_table.py`, from [results/](results/).

| Profile | Task | Seeds | Passed (95 % lower bound) | Mean score (95 % interval) | Mean time | Images | Worst d50/target | Worst CNR | Probe current |
|:--|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| A, twin | S1-a | 70-199 | 130/130 (≥ 97.1 %) | 0.98210 (0.98182-0.98237) | 1.093 s | 5.65 | 0.922 | 5.58 | 29.8 nA |
| A, twin | S1-b | 70-199 | 130/130 (≥ 97.1 %) | 0.98388 (0.98364-0.98411) | 0.983 s | 5.49 | 0.693 | 6.19 | 26.6 nA |
| A, twin | S1-c | 70-199 | 130/130 (≥ 97.1 %) | 0.97827 (0.97798-0.97853) | 1.333 s | 5.65 | 0.186 | 6.00 | 29.7 nA |
| **A, twin** | **all** | 70-199 | **390/390** | **0.98142 (0.98117-0.98164)** | **1.137 s** | 5.59 | 0.922 | 5.58 | |
| B, real-tool currents | S1-a | 70-199 | 130/130 (≥ 97.1 %) | 0.97125 (0.97076-0.97171) | 1.777 s | 6.62 | 0.464 | 5.59 | 7.88 nA |
| B, real-tool currents | S1-b | 70-199 | 130/130 (≥ 97.1 %) | 0.97121 (0.97069-0.97170) | 1.779 s | 6.66 | 0.466 | 6.30 | 3.67 nA |
| B, real-tool currents | S1-c | 70-199 | 130/130 (≥ 97.1 %) | 0.95954 (0.95907-0.95999) | 2.531 s | 6.62 | 0.092 | 5.98 | 8.04 nA |
| **B, real-tool currents** | **all** | 70-199 | **390/390** | **0.96733 (0.96686-0.96778)** | **2.029 s** | 6.63 | 0.466 | 5.59 | |

- *Passed:* the 95 % lower bound is the Wilson score interval per task (130 independent states). It is not a bound for 390 runs, because S1-a and S1-c share states.
- *Mean score interval:* 95 % bootstrap over seeds (2000 resamples), so the shared states are counted once.
- *Mean time:* simulated instrument time, not wall-clock time.
- *Worst d50/target:* the largest ratio over all runs; pass below 1. d50 is the twin's probe diameter, not a resolution measured on the image.
- *Worst CNR:* the smallest CNR the scorer computed; pass at 5 or more.

**Baseline, not a held-out comparison.** Our first controller, `analytical_rose` (six focus images, fixed per-task plan), ran only on tuning seeds 0-49: 143/150 passed, mean score 0.92790, mean time 1.641 s, 7.09 images. All 7 failures are S1-b, on resolution (worst d50/target 1.690). See [docs/DETAILS.md](docs/DETAILS.md#earlier-controllers).

**What the score means.** 0.98142 corresponds to about 1.1 s of simulated time per passing run. Profile B is 0.014 lower because the lower current forces slower scans (rate 3-4 instead of 1-2), not because runs fail.

![Two histograms for profile A, held-out seeds 70-199, colored by task. Left: d50 divided by target; every run is below 1, the worst at 0.92 (S1-a). Right: CNR divided by 5; every run is above 1, the lowest at 1.12.](docs/figures/margins_rose_adaptive_twin.png)

*Takeaway: no held-out run came within 7 % of the resolution limit or 11 % of the CNR limit.*

**Focus fit on images with a known answer.** On 12 synthetic image pairs with known focus and astigmatism (up to ±0.4 µm), the fit's focus error is 5.4 nm median and 11.6 nm maximum. The A1 error is 16 nm median and 46 nm maximum ([tests/validate_focus_model.py](tests/validate_focus_model.py)).

**Ablations** (tuning seeds, [results/ablations/](results/ablations/)): without the guard, 2/70 S1-a runs fail (seeds 10 and 15). Full spherical-aberration refocus (factor 1 instead of 0.5) raises the worst S1-a d50 from 1.62 nm to 1.84 nm. A CNR margin of 1.1 instead of 1.2 saves no time. Profile B without the stigmator verification pair fails S1-a seeds 93 and 139.

## Option A (added after submission, before the hackathon deadline)

The same analytical core also runs on the challenge's default backend, the EDMORE twin server (option A): 900/900 runs passed on held-out seeds 700-999, mean score 0.960, and 300/300 with stigmator and alignments carried over from the previous run. The main changes: a Gaussian instead of a disc probe model, two column alignments measured from image shifts, and a table of the convergence angle against probe current. Code, results and limits are in [option_a/](option_a/README.md). The submitted solver and the results above are unchanged; option A scores use different time accounting and are not comparable to them.

## Where machine learning fits

The controller uses **no trained model and no training data**. It is a physical forward model (the probe OTF above) with a maximum-likelihood fit of three parameters per image pair. We do not call that fit machine learning.

The only quantities chosen by looking at results are thresholds and margins in [tasks_s1.yaml](sem_s1/config/tasks_s1.yaml) and the profiles, chosen on seeds 0-69:
- CNR margin 1.2 and pixel = d_target/2.4,
- guard thresholds 0.45 µm (focus jump), 0.70 µm (|A1|), 0.10 µm and 0.15 µm (standard errors), guard offsets ±0.35 µm,
- spherical-aberration refocus factor 0.5,
- probe-size back-off at 0.5 × target (profile A) and stigmator verification above 0.4 µm (profile B),
- focus offsets ±6 µm and ±0.6 µm and the focus-image pixel sizes.

The contrast constants K (0.030, 0.044 and 0.0416 per √electron for S1-a, S1-b and S1-c) were fitted once on twin practice images for the baseline and kept.

## Test it yourself

Tested on Linux (Debian 12 bookworm, x86-64, AMD Ryzen 9 7900X, 24 threads), from a fresh Python 3.13.18 environment on a clean copy of the published files (`git archive`). The commands use only portable paths.

**Setup** (Python 3.13; 3.12 or newer is required by numpy 2.5; install took 24 s):

| Linux / macOS | Windows (PowerShell) |
|:--|:--|
| `python3 -m venv .venv` | `py -3.13 -m venv .venv` |
| `source .venv/bin/activate` | `.venv\Scripts\Activate.ps1` |
| `python -m pip install -r requirements-lock.txt` | `python -m pip install -r requirements-lock.txt` |

Alternative with conda or mamba: `mamba env create -f environment.yml`, then `mamba activate mic-3-24`. All commands below run from the repository folder and are the same on every platform.

**Tier 1: recompute the published tables (no simulation, under 30 s).**

```sh
python -m sem_s1.report per_task results/rose_adaptive_twin.csv results/rose_adaptive_real.csv
python docs/results_table.py
python -m tests.validate_focus_model
```

*Proves:* the numbers in this README and the report follow from the saved per-run results, and the focus fit recovers known focus and astigmatism on synthetic images.
*Expected:* `per_task` prints 130/130 for every task and ends with `rose_adaptive_twin: mean score 0.98142, seed-clustered bootstrap 95% CI 0.98117–0.98164 (130 seeds)` and `rose_adaptive_real: mean score 0.96733, ... 0.96686–0.96778`. `results_table.py` prints the table above. `validate_focus_model` ends with `focus error: median 5.4 nm, max 11.6 nm`, `A1 error: median 15.8 nm, max 46.2 nm`, `z-score RMS: focus 1.42, A1x 2.51, A1y 2.07`.
*Measured:* 16 s, 1 s and 12 s.

**Tier 2: one real run on the simulator, scored by the official harness (about 1 min).**

```sh
python -m sem_s1.bench rose_adaptive S1-a,S1-b,S1-c 0 my_runs/seed0.json
python -m sem_s1.report export my_runs/seed0.json my_runs/seed0.csv
```

*Proves:* the submitted solver runs end to end, and the score comes from the challenge's own scorer. `sem_s1/bench.py` opens a session with `mlm3.sem.open_session(task, seed, prefer="harness")`, calls our `solve`, then scores the last image with `mlm3.sem.score.score_s1`. Both come from [MLM3_Challenges/](MLM3_Challenges/), the official challenge repository. Our copy is code-identical to upstream commit `0a7f657` (only comments and docstrings were removed); the twin in [EDMORE/](EDMORE/) likewise matches commit `2a342b2`.
*Expected:*
```
rose_adaptive S1-a seed 0 pass True score 0.983 t 1.0s res 0.71 nm px 0.83 cnr 6.4 frames 5 ...
rose_adaptive S1-b seed 0 pass True score 0.985 t 0.9s res 1.45 nm px 1.67 cnr 7.0 frames 5 ...
rose_adaptive S1-c seed 0 pass True score 0.979 t 1.3s res 0.71 nm px 4.17 cnr 6.0 frames 5 ...
overall score 0.982
```
The three rows of `my_runs/seed0.csv` are identical to the seed-0 rows of [results/rose_adaptive_twin.csv](results/rose_adaptive_twin.csv). The simulator is deterministic per seed.
*Measured:* 46 s.

**Unit tests (21 tests, about 45 s, one runs a full seed):**

```sh
python -m unittest discover -s tests
```

*Expected:* `Ran 21 tests in 34s` and `OK`. *Measured:* 43 s wall.

**Tier 3 (optional): the full held-out set and calibration.**

```sh
python -m sem_s1.bench rose_adaptive S1-a,S1-b,S1-c 70-199 my_runs/heldout_A.json --jobs 12
python -m sem_s1.bench rose_adaptive S1-a,S1-b,S1-c 70-199 my_runs/heldout_B.json --jobs 12 --instrument gemini500_real.yaml
python -m sem_s1.report export my_runs/heldout_A.json my_runs/heldout_A.csv
python -m sem_s1.report export my_runs/heldout_B.json my_runs/heldout_B.csv
python -m sem_s1.report per_task my_runs/heldout_A.csv my_runs/heldout_B.csv
python -m sem_s1.calibrate --kv 15 --out my_runs/my_tool_15kV.yaml
```

*Proves:* the full held-out tables, and that `calibrate` recovers the twin's optics from images.
*Expected:* the per-task table of Tier 1, with the same mean scores and intervals. `calibrate` writes α = 0.007613 rad at 15 kV and the stigmator matrix [[-0.5068, -0.6942], [0.7451, -0.5088]], the values in [gemini500_real.yaml](sem_s1/config/gemini500_real.yaml); the twin's true values are 7.787 mrad (2.2 % off) and [[-0.541, -0.763], [0.787, -0.491]].
*Measured (12 workers):* profile A 13.4 min, profile B 21.0 min, `calibrate` 38 s. All 780 exported rows were identical to [results/rose_adaptive_twin.csv](results/rose_adaptive_twin.csv) and [results/rose_adaptive_real.csv](results/rose_adaptive_real.csv).

<details><summary>Troubleshooting</summary>

- `ModuleNotFoundError: cv2` or `numba`: the simulator needs them. Install from `requirements-lock.txt`, not only `requirements.txt` on an old Python.
- `... was run with other settings ...; use a new output file`: `sem_s1.bench` resumes an existing output file and refuses to mix settings. Use a new file name.

</details>

## Limits

- **Everything is simulated** on the GeminiSEM 500 digital twin. Nothing has been tested on a real microscope.
- **Simulator backend.** All scores above come from the official scorer on the challenge's in-process harness (option B), whose clock charges a fixed cost per action. The option A version in [option_a/](option_a/README.md) was added after submission, before the hackathon deadline.
- **Same model family.** The fit uses a probe model of the same family as the twin's, so the scores do not measure robustness to model error.
- **Resolution and CNR are not measured on our image.** "Resolution" as scored is the twin's probe diameter d50. Our controller measures no CNR on the image either: it plans the exposure from the current readback and a contrast constant K fixed per task. The 20 % CNR margin covers a K up to 17 % lower than assumed (1/1.2); a larger error would fail the CNR check.
- **Simulated time is not real time.** The twin charges 0.05 s per WD move, 0.2 s per current change, and no command latency or settling. On a real tool, overheads would be larger and the relative saving smaller.
- **Held-out seeds 70-199 are not fully blind.** `rose_speed`, whose focus settings `rose_adaptive` keeps, had already run on them. Profile B's stigmator verification pair was added after its first held-out run failed S1-a seeds 93 and 139.
- **130 independent states, not 390.** S1-a and S1-c share instrument states. The pass-rate lower bound of 97.1 % is per task, not for 390 runs.
- **Currents.** Profile A uses up to 30 nA, more than the real tool was measured at (8.67 nA at 15 kV, 5.06 nA at 5 kV). Profile B stays within those currents but uses optics calibrated on twin images.
- **Fit uncertainty is too small.** The fit's reported standard errors are 1.4-2.5× too small (z-score RMS 1.42 to 2.51 in 12 synthetic tests on the model's own forward model).
- **Not modeled:** lens hysteresis, charging, contamination, beam shift after a current change.
- **Dose.** The final S1-a frame receives about 0.9 C/cm² (57,700 e/nm², median), and the focus images land on the same area.

## Future work

| Limit | Next step | Experiment that would settle it |
|:--|:--|:--|
| Only simulated | Run profile B on the real GeminiSEM 500 | Gold-on-carbon standard, 20 random start states per task; measure resolution on the image (edge or FRC) and CNR on the image |
| Same model family | Fit with a mismatched probe | Twin with source size, chromatic and diffraction terms the fit does not have; report pass rate and focus error |
| Held-out seeds not blind | Fresh seeds | Freeze code and settings, run seeds 200-399 once, report as is |
| K fixed per task, no CNR on the image | Measure K in situ | Estimate signal and noise from the focus pairs; compare with the scorer's CNR over all seeds |
| Uncertainty too small | Calibrate the standard errors | Scale the Hessian errors on synthetic tests until z-score RMS is 1; re-check the guard rate |
| Simulated time, no hysteresis or settling | Real-tool timing | Log command latency, settle time and hysteresis-safe WD approach on the real tool; recompute the score with measured times |
| Optics calibrated on twin images | Calibrate on the real tool | `sem_s1.calibrate` on the real GeminiSEM 500; compare α and stigmator matrix with the twin's |
| Dose on the focus area | Focus next to the final field | Move the focus pairs to an adjacent area; measure the effect on focus error |

## Repository map

| Path | What it is |
|:--|:--|
| [sem_s1/solvers/rose_adaptive.py](sem_s1/solvers/rose_adaptive.py) | **the submission** |
| [sem_s1/analytical/model.py](sem_s1/analytical/model.py) | probe model and maximum-likelihood fit |
| [sem_s1/config/](sem_s1/config/) | instrument profiles (A, B) and task settings |
| [sem_s1/scope.py](sem_s1/scope.py), [profile.py](sem_s1/profile.py) | SmartSEM wrapper with safety limits; YAML loading |
| [sem_s1/calibrate.py](sem_s1/calibrate.py) | measures a profile on a new tool |
| [sem_s1/bench.py](sem_s1/bench.py), [report.py](sem_s1/report.py) | benchmark runner (official harness and scorer); tables and figures |
| [sem_s1/solvers/analytical_rose.py](sem_s1/solvers/analytical_rose.py), [sem_s1/experiments/](sem_s1/experiments/) | baseline and earlier variants (`rose_speed`, `rose_fine4`, `rose_fastfocus`) |
| [results/](results/), [results/ablations/](results/ablations/) | per-run CSVs of every reported run |
| [tests/](tests/) | unit tests, end-to-end test, synthetic focus-fit validation |
| [docs/](docs/) | figures and their scripts, [DETAILS.md](docs/DETAILS.md), video sources, report build |
| [option_a/](option_a/README.md) | added after submission, before the hackathon deadline: the same method on the EDMORE twin server (code, results, how to run) |
| [MLM3_Challenges/](MLM3_Challenges/), [EDMORE/](EDMORE/) | official harness and twin, copies for standalone use (see [SOURCES](SOURCES) and each NOTICE) |

## Use it on another microscope

1. Copy [gemini500_real.yaml](sem_s1/config/gemini500_real.yaml). Set the aperture index, the probe-current range, the scan-rate dwell table and the safety limits.
2. Measure the optics from images of a gold-on-carbon standard: `python -m sem_s1.calibrate --kv 15 --out my_tool_15kV.yaml`. It measures the convergence angle α (from how blur grows through focus), the stigmator matrix (from symmetric ±2 % steps) and the focus shift against probe current. On the twin it recovered α within 2.2 % at 15 kV and 0.2 % at 5 kV, and the stigmator matrix within 4-9 % per element. Add `--merge-into my_tool.yaml` to write the results into the profile.
3. Measure the contrast constant K once per specimen and detector: CNR of one test frame divided by √(electrons per pixel). Set it and the targets in [tasks_s1.yaml](sem_s1/config/tasks_s1.yaml).
4. Another vendor: re-implement the four calls in [scope.py](sem_s1/scope.py) (Get, Set, Execute, Grab).

All profile entries, extension points and benchmark options: [docs/DETAILS.md](docs/DETAILS.md).

## License and credits

The vendored [MLM3_Challenges/](MLM3_Challenges/) (Christoph T. Koch) and [EDMORE/](EDMORE/) (the EDMORE contributors, including the SEM twin and emtwin) are under the Apache License 2.0; see their LICENSE and NOTICE files. Upstream commits: [SOURCES](SOURCES) (MLM3_Challenges `0a7f657`, EDMORE `2a342b2`). ZEISS, GeminiSEM and SmartSEM are trademarks of their owners. Our own code (everything outside those two folders) has no separate license file.

## References

- Albert Rose, "The sensitivity performance of the human eye on an absolute scale", *Journal of the Optical Society of America* **38**, 196-208 (1948).
- J. I. Goldstein, D. E. Newbury, J. R. Michael, N. W. M. Ritchie, J. H. J. Scott, D. C. Joy, *Scanning Electron Microscopy and X-Ray Microanalysis*, 4th ed., Springer, New York (2018). Source of the threshold-current (Rose) equation for SEM imaging.

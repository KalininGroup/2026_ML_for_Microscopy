# TipAUDIT: online detection and classification of AFM tip degradation

**TipAUDIT** (**Tip** **AU**to **D**etection and **I**dentifying **T**ool) analyzes atomic
force microscopy (AFM) topographs line by line during acquisition. It raises an alarm
when it detects a change in tip geometry, then classifies the change without revising
the alarm line. Across the 40 damaged validation scans, median detection latency was
2.5 lines, including penalties for missed and premature alarms.

**ML for Microscopy Hackathon 3 (December 2026) · Challenge 3.10: SPM Tip Degradation Detection**

The challenge uses simulated AFM topographs. Here, *tip damage* refers to the four
modes of tip degradation in the benchmark: gradual blunting, abrupt fracture,
double-tip formation and debris pickup.

Team: Giang Vũ, Minh Phạm, Duy Nguyễn

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/demo_live_val_007_dark.gif">
  <img src="results/figures/demo_live_val_007.gif" alt="Live demo of the simulated scan scan_val_007: debris pickup at line 318, alarm at line 319, damage type named as debris pickup">
</picture>

**Blind test:** replay all 50 blinded scans line by line on the
[interactive results page](https://uegn.github.io/TipAUDIT/).

**Why it matters:** stopping at our alarm would have spared 74% of the lines that the
validation scans recorded with a damaged tip. An alarm with a named damage type is the
trigger automated SPM needs to pause, exchange or condition the tip, and resume. More in the
[summary](docs/SUMMARY.md).

## What's in the dataset?

An AFM topography image is acquired one scan line at a time, and it is the surface dilated by
the tip shape. If the tip apex changes part-way through a scan, the features imaged after
that are distorted. At the line rates used here (1 to 2.5 Hz), a scan takes 7 to 17 minutes.

The organizers released 200 labelled scans (150 training, 50 validation) and keep 50 more for
a blind test. Their simulator scans a known surface with a known
tip. In a damaged scan the tip changes at one line, the **onset**, and stays changed to the
end, so the onset is known exactly.

- **Samples.** Beads, pores, gratings, fibers, bacteria and DNA. Most of these surfaces are
  synthetic. Measured data are in 13 of the 200 public scans, where a real AFM image
  serves as the surface; the simulator then scans it again with its own tip.
- **Images.** 1024 × 1024 pixels at 1 or 5 nm per pixel, with trace and retrace for every
  line. They are raw topography: the simulator adds tilt, bow, drift, line-to-line offsets,
  noise and feedback tails behind steep edges, and nothing is levelled.

Four kind of damaged tip:

| Kind | What happens to the tip at the onset | What it does to the image |
| --- | --- | --- |
| [Gradual blunting](results/figures/phase0_class1_gradual_blunting.png) | The apex radius grows a little with every line | Features slowly get wider and edges rounder |
| [Abrupt fracture](results/figures/phase0_class2_abrupt_fracture.png) | The tip end breaks off, leaving a blunter or flat apex | Edges are suddenly rounder from one line to the next |
| [Double tip](results/figures/phase0_class3_double_tip.png) | A second apex appears beside the first, up to about 40 nm away | Every feature gets an offset ghost copy |
| [Debris pickup](results/figures/phase0_class4_debris_pickup.png) | A particle sticks to the tip | Every feature takes on part of the particle's shape |

## Detection and scoring

After acquiring line *y*, the detector returns a degradation probability and class
probabilities using only lines 0 through *y*. The **alarm line** is the first line at
which the degradation probability reaches or exceeds the decision threshold τ.

- **Detection latency.** For an alarm at or after onset, latency equals the difference
  between the alarm line and *y*₀. A premature alarm and a missed event incur the same penalty: 1024 − *y*₀ lines.
  The challenge limits the false-alarm rate to 5% of clean scans.
- **Classification and reconstruction.** The detector identifies the damage mode.
  After acquisition, it estimates the apex radius for each line and reconstructs the
  input surface before simulated tip dilation.

A change in tip geometry need not produce contrast on a flat region. The benchmark
defines a change as observable when the noise-free images simulated with the altered and
nominal tips differ by more than 0.3 nm at any pixel in a line. In the 30 training scans
with gradual blunting, the median delay from onset to the first observable line was
7 lines. In 5 of 40 public double-tip scans, the difference never exceeded 0.3 nm.
The benchmark did not assess visual detection by human observers.

- [Dataset and scoring rules](notes/DATA_FACTS.md)
- [Project summary](docs/SUMMARY.md) · [Two-page Word document](docs/TipAUDIT_Challenge_3.10_Summary.docx)
- [Two-minute video script](docs/VIDEO_SCRIPT.md)

## Detection, classification and reconstruction

[CombinedDetector](src/tipdet/detectors.py) combines a statistical test for abrupt height
changes with two convolutional neural networks (CNNs). The spike test and **TipNet**
determine the alarm line (phases 1–2). **EventNet** classifies the event after the alarm
(phase 3). Reconstruction uses the complete scan (phase 4). Neither classification nor
reconstruction changes the alarm line.

The four animations show the same validation scan, `scan_val_007`: a kinetoplast DNA
network sampled at 1 nm per pixel and 0.58 s per line. The simulator introduces debris
pickup at line 318. The plotted signals and estimates come from the detector run on this scan.

### Phase 1: estimate the baseline from the first 10% of the scan

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/method_phase1_baseline_val_007_dark.gif">
  <img src="results/figures/method_phase1_baseline_val_007.gif" alt="TipNet baseline for scan_val_007: the median damage logit over lines 33–102 compared with the reference median from clean training scans.">
</picture>

The earliest permitted onset is line 103. After a 33-line initialization period, TipAUDIT computes
the median TipNet damage logit over lines 33–102 (70 lines). Dense DNA networks, for
example, can yield elevated logits even with the nominal tip. The reference is the median of the 30
baseline values from clean training scans. If the scan baseline exceeds this reference,
the detector subtracts the difference from subsequent damage logits.

For `scan_val_007`, the scan and reference medians are −1.926 and −1.944, respectively.
The offset is 0.017, calculated before rounding the medians.

### Phase 2: detect changes in tip geometry after each line

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/method_phase2_detect_val_007_dark.gif">
  <img src="results/figures/method_phase2_detect_val_007.gif" alt="TipNet activations and damage score alongside the spike statistic for scan_val_007. The spike test triggers the alarm at line 319.">
</picture>

Either test can trigger the alarm. Once triggered, it remains active for the rest of the scan.

- **Spike test for abrupt changes.** The test assumes that adjacent lines usually sample
  similar topography. In the simulator, expanding the tip’s contact envelope at a
  fixed apex reference can only raise the ideal local height or leave it unchanged.
  For example, the flanks of a protrusion can broaden without any increase in peak
  height.
  For a candidate change at line *c*, the test compares the height difference between
  lines *c* − 1 and *c* with the mean of the two neighboring line differences. This
  requires line *c* + 1. The test estimates noise from the trace–retrace mismatch,
  discounts excursions of mixed sign and normalizes the positive excursion against
  earlier values in the same scan. A large upward excursion can indicate a tip change,
  although a sample edge can also trigger the test. No training is required.
- **TipNet for gradual or weak changes.** The causal CNN processes the current line
  and the preceding 32 lines. Its baseline-corrected damage logit must exceed the
  threshold on three consecutive lines.

In `scan_val_007`, the spike test evaluates the change at line 318 when line 319 arrives.
The dimensionless spike ratio reaches 11.8, above the threshold of 4.5. No earlier ratio
exceeded 0.7. The TipNet criterion alone would have triggered at line 328.

Together, the tests take approximately 2 ms per line on one CPU core, compared with
0.4–1 s for acquisition. We selected the two thresholds jointly on the 150 training
scans to minimize mean penalized latency subject to the 5% false-alarm limit
(at most 1 of 30 clean training scans). [Detector settings](models/combined.json)

**[TipNet](src/tipdet/model.py) architecture and training** (approximately 59,000 parameters)

- **Inputs.** The four channels are median-centered height, the first height difference
  along the fast-scan axis, the median-centered trace–retrace difference and the pixel
  pitch (1 or 5 nm). For the height channel, we align the trace and retrace by their
  median offset and take the pointwise minimum to suppress feedback tails. We subtract
  the line median and divide heights in nanometers by 10. Median subtraction
  removes the line offset, not the tilt.
- **Architecture.** Five causal convolutional layers have 16, 32, 32, 48 and 48 output
  channels. Dilation factors of 1, 1, 2, 4 and 8 along the slow-scan axis give a receptive
  field of 33 lines. After maximum and mean pooling along the fast-scan axis, the output
  layers return seven values per line: one damage logit, five class logits (clean plus
  four damage modes) and the logarithm of the apex radius in nanometers.
- **Training.** We trained TipNet with AdamW for 30 epochs on 4,500 simulated strips of
  320 lines each. We generated 3,000 strips from the organizers’ six analytic surface
  classes and 1,500 from [additional synthetic surfaces](src/tipdet/scenes.py) that
  approximate the other sample morphologies in the public dataset. A line at or after
  onset receives a positive label if at least one pixel in the most recent 33 lines
  differs by more than 0.3 nm from the corresponding noise-free nominal-tip image.
  We used no public scans to train the network.

### Phase 3: classify the event after the alarm

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/method_phase3_classify_val_007_dark.gif">
  <img src="results/figures/method_phase3_classify_val_007.gif" alt="EventNet processes six channels over a 224-line window in scan_val_007 and assigns 96% of the probability across the four damage modes to debris pickup.">
</picture>

A single line may not distinguish fracture from double-tip formation. **EventNet**
compares 128 lines before the alarm with 96 lines starting at the alarm, for a total
of 224 lines. The 96 lines include the alarm line itself, leaving 95 additional
lines to acquire. Until then, TipAUDIT uses provisional class scores from TipNet.

EventNet runs when the window is complete and again at the end of the scan. If the
window extends beyond a scan boundary, the input contains masked, zero-padded rows. The six input
channels comprise TipNet’s four channels, the height difference between successive lines
and a mask identifying valid rows. The network has approximately 266,000 parameters,
five convolutional layers, pooling and two fully connected layers. We trained it on
windows from the same simulated strips, using those with observable damage.

For `scan_val_007`, the detector raises the alarm at line 319. At line 414, EventNet
assigns 96% of the probability across the four damage modes to debris pickup, consistent
with the simulation label. Classification does not change the alarm line.
The scorer assigns the clean class if no alarm occurs; otherwise, it selects the
most probable damage mode on the final line.

### Phase 4: estimate the effective tip radius and reconstruct the surface

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/method_phase4_reconstruct_val_007_dark.gif">
  <img src="results/figures/method_phase4_reconstruct_val_007.gif" alt="Post-scan reconstruction for scan_val_007: per-line radius estimates, the fitted tip profile and the effect of erosion at the edge of the DNA network.">
</picture>

Only this phase uses the complete image. The detail view shows the lower right edge
of the DNA network, with DNA on the left and exposed substrate on the right.

- **Effective apex radius.** We fit a piecewise-linear profile to TipNet’s per-line
  estimates: a nominal radius of 2 nm, a linear increase and a plateau. A one-line
  increase represents a step. If no alarm occurs, the radius remains at 2 nm.
  In `scan_val_007`, the fit reaches 7.1 nm at line 414. This is an effective radius,
  not a measurement of the attached particle.
- **Tip geometry.** We model the probe as a cone with a 15° half-angle and a spherical
  cap. For erosion, we round the fitted radius down to the nearest value on the radius grid.
- **Surface reconstruction.** We combine trace and retrace, remove line offsets, tilt and
  bow, and apply a 3 × 3 median filter. We then erode the leveled image with the tip
  kernel for each line, following [Villarrubia’s morphological reconstruction](https://doi.org/10.6028/jres.102.030),
  often called tip deconvolution. Along the displayed profile, erosion lowers the
  apparent height by up to 0.9 nm and narrows the features at the network edge.

A single radius cannot describe the multiple contacts introduced by debris pickup.
The reconstruction reduces broadening but leaves displaced replicas in the image.
Erosion cannot recover the geometry of regions the tip never contacted. Across the
20 validation scans with blunting or fracture, we computed the root-mean-square
error (RMSE) in apex radius from onset to the final line for each scan. The mean RMSE
was 11.6 nm for TipAUDIT and 11.4 nm for the organizers’ baseline.

In the grating scan `scan_val_029`, the simulator introduced a fracture at line 185
and the detector raised the alarm at line 186
([dark animation](results/figures/method_phase4_reconstruct_val_029_dark.gif) ·
[light animation](results/figures/method_phase4_reconstruct_val_029.gif)).
The fractured tip retained a single rounded apex. The simulated radius jumped
from 2 nm to 19.7 nm at fracture. The post-scan fit instead rose from the nominal
2 nm to 20.1 nm over lines 183–198. This fitted interval does not define the onset
or the alarm line.

The grating provides a direct comparison across its step edges. At half depth, the
trench width was 28 nm with the fractured tip and 56 nm after erosion. The nominal
tip recorded 54 nm across the same trench before fracture. The earlier profile is a
reference measurement, not the exact surface profile.

As a separate check, we applied Villarrubia’s blind tip reconstruction to four bead
scans. We estimated tip geometry from the images alone, separately before and after
the alarm. The method yields an outer bound on tip shape under the geometric model.

Technical notes: [online detection](notes/PHASE3_DETECTOR.md) ·
[classification and reconstruction](notes/PHASE4_SECONDARY.md) ·
[line-by-line signal analysis](notes/PHASE2_SIGNALS.md)

## Validation results

We replayed all 50 public validation scans (40 damaged, 10 clean) line by line through
the organizers’ evaluation harness. For this comparison, we calibrated both TipAUDIT
and the organizers’ baseline on the 150 training scans only. The mean and median
latencies include the penalties for premature and missed alarms.

| Validation metric | Organizers’ baseline | TipAUDIT |
| --- | ---: | ---: |
| Valid detections out of 40 damaged scans | 16 | **33** |
| Median latency (lines) | 184 | **2.5** |
| Mean latency (lines) | 283.2 | **112.7** |
| Detections at onset or one line later, out of 40 | 0 | **20** |
| False alarms out of 10 clean scans | 1 | 1 |
| Macro-F1 across all five classes (0–1; higher is better) | 0.25 | **0.78** |
| Mean post-onset apex-radius RMSE for blunting and fracture (nm) | 11.4 | 11.6 |

### Detection outcomes by damage mode

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/results_validation_dark.gif">
  <img src="results/figures/results_validation.gif" alt="All 50 validation scans grouped by true class and marked by detection outcome, with counts of valid detections for TipAUDIT and the organizers’ baseline.">
</picture>

**Left.** Rows correspond to the five ground-truth classes. The figure groups 32 of the 50 scans
as prompt detections or correct negatives: 23 damaged scans triggered within 10 lines
of onset and 9 clean scans produced no alarm.
Another 10 detections occurred more than 10 lines after onset. The remaining 8 outcomes
comprised 6 missed events, 1 premature alarm and 1 false alarm on a clean scan.

**Right.** Each damage mode has 10 validation scans. TipAUDIT detected 9 fractures
versus 3 for the baseline, and 7 double tips versus 0. These were the two largest gains.

### Representative validation scans

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/demo_types_val_dark.gif">
  <img src="results/figures/demo_types_val.gif" alt="Four validation scans, one per damage mode. Each panel shows the developing topograph, TipNet and spike-test scores, and the predicted class distribution.">
</picture>

Each panel shows the topograph acquired so far, the evidence from TipNet (“network”)
and the spike test, and the class probabilities after the alarm. We streamed each
scan line by line using the same protocol as in validation.

| Scan | Simulated change | Detection latency | Classification |
| --- | --- | ---: | --- |
| `scan_val_033` | Gradual blunting | 25 lines | TipNet’s score increased gradually. EventNet identified blunting. |
| `scan_val_028` | Abrupt fracture | 133 lines | EventNet misclassified the fracture as blunting (41% for blunting versus 34% for fracture among the four damage modes). |
| `scan_val_008` | Double tip | 4 lines | EventNet identified a double tip. |
| `scan_val_030` | Debris pickup | 1 line | EventNet identified debris pickup. |

### Computational cost

Online detection takes approximately 2 ms per line on one CPU core, compared with
0.4–1 s to acquire a line. The [evaluation run](results/metrics.md) processed 10 scans in
parallel. Its higher reported cost of 12.49 ms per line includes post-scan radius
estimation and surface reconstruction, averaged over the 1024 lines of each scan.

### Supporting results

- [Training and validation metrics for all detectors](results/metrics.md)
- [Detections within specified numbers of lines after onset](results/phase5_summary.md)
- [Detection latency versus false-alarm rate](results/phase3_tradeoff.md)
- [Damage classification: confusion matrices](results/phase4_classification.md)
- [Radius and surface reconstruction on independent simulations](results/phase4_reconstruction.md)
- [Blind tip reconstruction](results/phase4_tip_reconstruction.md)
- [Alarm signals for each damage mode and a clean control](results/figures/phase3_alarm_examples.png)

## Failure analysis

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/demo_failures_val_dark.gif">
  <img src="results/figures/demo_failures_val.gif" alt="Gradual blunting in scan_val_006 triggers an alarm 130 lines after onset. Double-tip formation in scan_val_036 triggers no alarm.">
</picture>

**Left: gradual blunting.** In `scan_val_006`, the TipNet score rises slowly. Blunting
begins at line 182, but the alarm occurs at line 312, a delay of 130 lines.

**Right: double-tip formation.** Displaced replicas are visible in `scan_val_036`.
Neither test reaches its threshold at onset (line 326) or during the remaining 697 lines.

### Gradual and abrupt changes

| Validation outcome | Gradual blunting | Abrupt fracture, double tip or debris pickup |
| --- | ---: | ---: |
| Valid detections | 9 of 10 | 24 of 30 |
| First trigger: spike test / TipNet | 0 / 9 | 20 / 4 |
| Detections at onset or one line later | 0 | 20 |
| Median latency among valid detections (lines) | 70 | 1 |

In the 150 training scans, the detector identified 0 of 30 gradual changes and 60 of
90 abrupt changes within one line of onset. Among valid detections, median latency
was 51 lines for gradual blunting and 1 line for abrupt changes.

Most abrupt changes triggered promptly, but some weak changes triggered late or not
at all. For gradual blunting, the median validation latency was 70 lines among the
9 valid detections and 88 lines across all 10 scans under the challenge scoring rule,
which penalizes the missed event.

### Latency in gradual blunting

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/blunting_delay_dark.png">
  <img src="results/figures/blunting_delay.png" alt="Median penalized validation latency: 88 lines for blunting versus 1–2.5 lines for the abrupt modes. Individual bars mark onset, first observable contrast and alarm or scan end.">
</picture>

Each bar spans the interval from onset to the alarm or, for the missed event, to the
end of the scan. The short vertical mark indicates the first line that meets the
0.3 nm observability criterion.

1. **Onset to observable contrast.** The apex radius increases progressively. Among the
   9 detected blunting events, the median interval from onset to the first height
   difference above 0.3 nm was 16 lines (range 1–70). Across all 10 validation scans
   with blunting, including the missed event, the median was 18.5 lines.
2. **Observable contrast to alarm.** For the 9 detected events, the median additional
   delay was 54 lines. At the alarm, the median simulated apex radius was approximately
   10 nm (range 2.5–19 nm), up from the nominal 2 nm. Reducing this
   interval would limit the number of distorted lines acquired before detection.
3. **Persistence criterion.** The preceding interval includes the three-line persistence
   test. TipNet triggers on the third consecutive score above the calibrated threshold,
   two line intervals after the first score in that sequence. A transient change in apex
   configuration over a feature can reverse within a few lines. Requiring persistence
   could help retain usable data in such cases, but the benchmark contains no
   reversible events.

[Per-scan outcomes](results/failure_analysis.md) ·
[Analysis](scripts/failure_analysis.py) · [Animation](scripts/make_demo_failures.py) ·
[Figure generation](scripts/make_limits_figure.py)

## Other limitations

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/limits_validation_dark.png">
  <img src="results/figures/limits_validation.png" alt="Ten validation scans with errors other than gradual blunting, grouped by morphology and contrast. Markers indicate onset and alarm where applicable.">
</picture>

Excluding the 8 late or missed blunting events, 10 validation scans fell outside the
10-line criterion: 3 late detections, 5 misses, 1 premature alarm and 1 false alarm.

1. **Weak contrast at 5 nm per pixel.** In four scans of thin fibers or DNA strands,
   the maximum absolute height difference between the damaged- and nominal-tip images
   ranged from 1.9 to 2.7 nm. The detector flagged three events 44–261 lines after
   onset and missed one.
2. **Double-tip artifacts.** For the three missed double tips, the maximum height
   differences ranged from 0.3 to 5.1 nm when rounded to one decimal place.
   In `scan_val_026`, the unrounded maximum was below 0.3 nm (approximately 0.29 nm).
   A recessed secondary apex contributes only where local relief brings it into contact.
   Sparse or low-relief
   features can therefore produce weak or intermittent replicas without an abrupt
   increase in the spike score or sustained broadening. TipAUDIT raised valid alarms in
   16 of 30 training scans with double tips.
3. **Sample morphology.** On large, smooth bacterial features, the detector missed one
   debris pickup and produced the only false alarm among clean validation scans. In a
   separate scan, a flat-topped feature triggered the spike test 242 lines before the
   simulated damage.

### False alarms, classification and reconstruction

- **False alarms.** TipAUDIT raised 1 false alarm in 30 clean training scans and 1 in
  10 clean validation scans (10%). The validation rate alone exceeded the 5% limit.
  The pooled rate was 2 of 40 (5%), exactly the challenge limit.
- **Classification.** Among the 33 correctly detected events in the validation set,
  EventNet distinguished gradual from abrupt changes in 32 and identified the
  exact damage mode in 30.
  Across all 129 valid detections in the public dataset, the corresponding counts
  were 126 and 112. Most errors involved confusion among fracture, double-tip
  formation and debris pickup.
- **Reconstruction.** The single-apex model approximates blunting and some fractures
  but cannot represent multiple contacts or remove their replicas. For blunting and
  fracture, validation radius RMSE averaged 11.6 nm for TipAUDIT and 11.4 nm for
  the baseline.
  The public release lacks reference surface maps, so we evaluated surface height on
  32 additional simulations. Mean surface RMSE was similar for the two methods
  (2.71 nm for TipAUDIT and 2.79 nm for the baseline).
- **Blind tip reconstruction.** This separate analysis constrains the outer envelope
  of the tip. A tight bound requires sample features sharper than the tip. The
  detector does not use the blind estimate for surface reconstruction.

### Further tests

For gradual blunting, we plan to accumulate weak evidence over successive lines.
An initial implementation increased premature alarms. We also plan to expand the
training set to include more thin fibers and large, smooth features. A 90° rescan
could help verify a suspected slow change by exchanging the fast- and slow-scan axes
while keeping the tip orientation fixed in the laboratory frame.
The simulator supports this operation, but the streaming detector cannot request it.

## How to run

### Blind-test inference on Linux or macOS

Inference uses Python 3.12, NumPy, SciPy and PyTorch 2.14.1. The CPU build is sufficient.
Once the dependencies and blind-test package are available locally, inference requires
no GPU, network connection or public practice scans. We tested the workflow on Windows but have
not run the commands below on Linux or macOS.

From the repository root, set `TIPDET_DATA` to the organizers’ extracted package
containing `code/`, `data/` and `setup_env.sh`. Set `BLIND` to the directory containing
the blind manifest and the corresponding `.afmr` files. If the environment is not
already installed, run the commented setup command once before installing PyTorch.

```bash
export TIPDET_DATA="/path/to/organizer/package"
BLIND="/path/to/blind/scans"
# For initial setup only (rerunning this command recreates the environment):
# sh "$TIPDET_DATA/setup_env.sh"
# On Linux, append --index-url https://download.pytorch.org/whl/cpu for CPU-only PyTorch.
sh "$TIPDET_DATA/setup_env.sh" python -m pip install -r requirements.txt
sh "$TIPDET_DATA/setup_env.sh" python scripts/make_submission.py \
  --manifest "$BLIND/manifest.json" --scans "$BLIND" --out predictions.csv
```

For a five-scan smoke test, point `TIPDET_DATA` to the public practice package with
its environment and PyTorch installed:

```bash
sh "$TIPDET_DATA/setup_env.sh" python scripts/make_submission.py \
  --practice val --limit 5 --out predictions_val_smoke.csv
```

### Calibration and repeatability

- The two internal thresholds in [combined.json](models/combined.json) come from the
  training scans. The [submission script](scripts/make_submission.py) fixes the final
  decision threshold at τ = 0.5000168718397554. Applying the organizers’ calibration
  rule to all 40 public clean scans yielded the same τ as calibration on the 30 clean
  training scans alone.
- To reproduce the submitted predictions, use the committed weights and thresholds
  in `models/`. Run inference before running [calibrate_combined.py](scripts/calibrate_combined.py)
  or [reproduce.ps1](scripts/reproduce.ps1), which can overwrite `models/combined.json`.
  [evaluate.py](evaluate.py) recalculates thresholds for its reports but does not
  change τ in the submission script.
- Inference uses one CPU thread and no random sampling. The `degraded`, `onset_line`
  and `predicted_class` fields should match the submitted values exactly. The least
  significant digits of the probabilities may vary across machines.

### Windows setup

1. Clone the repository and open it in VS Code.
2. Run the setup script in PowerShell from the repository root:

   ```powershell
   .\scripts\setup_data.ps1
   ```

   The script downloads the organizers’ 1.68 GB package into `data/`, verifies the
   SHA-256 checksum, extracts the archive and creates the pinned Python 3.12.16
   environment. It then installs PyTorch from [requirements-extra.txt](requirements-extra.txt).
   Git excludes `data/`.
3. In VS Code, press `Ctrl+Shift+P`, select **Python: Select Interpreter** →
   **Enter interpreter path** and enter
   `data\challenge_3_10\.afm-runtime\afm-challenge-310\python.exe`.

If PowerShell’s execution policy blocks the script, review the script before changing
the policy. On systems that permit a user-level change,
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` sets the policy for your account.

Run Python commands from the repository root through `py.cmd` to use the pinned environment.

### Interactive demonstration

```powershell
.\py.cmd -m jupyterlab
```

Open [demo.ipynb](notebooks/demo.ipynb) and run the cells to stream a validation scan
and monitor the alarm. GitHub also displays the saved notebook outputs.

The Plotly animations require the [presentation dependencies](requirements-presentation.txt)
and a local Chrome or Edge installation for Kaleido. Neither inference nor the notebook
requires these extras. Install the Python packages with:

```powershell
.\py.cmd -m pip install -r requirements-presentation.txt
```

### Reproduce the core evaluation

```powershell
.\scripts\reproduce.ps1             # Committed weights; approximately 25 min
.\scripts\reproduce.ps1 -Retrain    # Regenerate training data and retrain; approximately 2.5 h with a GPU
```

The script runs the tests, recalibrates the detector, evaluates the public scans and
regenerates the main metric tables, reconstruction results and two single-scan animations.
The failure analysis, additional figures, presentation animations and blind-test replay
have separate commands below.

### Generate blind-test predictions on Windows

Set `$blind` to the directory containing `manifest.json` and the blinded scan files:

```powershell
$blind = 'C:\path\to\blind\scans'
.\py.cmd scripts\make_submission.py --manifest "$blind\manifest.json" --scans "$blind"
```

The wrapper runs the organizers’ `blind_submit.py` with TipAUDIT and writes
[predictions.csv](predictions.csv) in approximately 2 min for 50 scans. The committed
file contains our predictions for all 50 blinded scans. To generate validation
predictions without replacing it, run:

```powershell
.\py.cmd scripts\make_submission.py --practice val --out predictions_val.csv
```

To rebuild the [interactive replay](docs/index.html), run
`.\py.cmd scripts\make_blind_page.py --blind "$blind"`. The script checks the alarm
line and predicted class for each scan against the submitted CSV.

### Individual analyses

Run `evaluate.py` before regenerating figures that read saved per-line outputs. The
training commands require four sets of simulated strips: `train`, `trainx`, `holdout`
and `holdoutx`. [reproduce.ps1](scripts/reproduce.ps1) specifies how to generate each set.

```powershell
.\py.cmd evaluate.py                            # All detectors; results/metrics.md (about 12 min)
.\py.cmd evaluate.py combined                   # Combined detector only
.\py.cmd -m unittest discover -s tests -v       # Causality and reconstruction tests
.\py.cmd scripts\calibrate_combined.py cnn_v2  # Training-set thresholds; models/combined.json
.\py.cmd scripts\phase5_summary_figure.py      # Validation summary figure and table
.\py.cmd scripts\make_demo_gif.py scan_val_042 # Single-scan animation
.\py.cmd scripts\phase3_tradeoff.py            # Latency versus false-alarm rate
.\py.cmd scripts\phase3_explain.py             # Alarm signals for four damage modes and a clean scan
.\py.cmd scripts\phase4_classification.py      # Class confusion matrices
.\py.cmd scripts\phase4_tip_reconstruction.py  # Blind tip estimates before and after the alarm
.\py.cmd scripts\phase4_reconstruction_eval.py # Radius and surface errors on simulations (about 8 min)
.\py.cmd scripts\make_sim_data.py --n 3000 --name train  # Analytic training strips (about 18 min)
.\py.cmd scripts\train_cnn.py --name cnn_v2 --train train,trainx --holdout holdout,holdoutx --epochs 30  # About 70 min on a GPU
.\py.cmd scripts\train_event_classifier.py --name event_v1  # About 25 min on a GPU
.\py.cmd scripts\eval_model_real.py cnn_v2     # Offline evaluation on the public scans
.\py.cmd scripts\phase2_signals.py             # Rank per-line signals (about 2 min)
.\py.cmd scripts\phase0_explore.py             # Dataset statistics and figures
.\py.cmd scripts\failure_analysis.py           # Training and validation outcomes by scan
.\py.cmd scripts\make_limits_figure.py         # Blunting delays and other failure cases
.\py.cmd scripts\make_phase_gifs.py            # Four phases for scan_val_007
.\py.cmd scripts\make_phase_gifs.py 4 scan_val_029  # Grating reconstruction
.\py.cmd scripts\make_demo_dashboard.py        # Live scan and validation overview
.\py.cmd scripts\make_demo_types.py            # One validation scan per damage mode
.\py.cmd scripts\make_demo_failures.py         # Delayed and missed detections
```

Append `dark` to any of the last six commands to generate its dark-background version.

## Repository layout

| Path | Contents |
| --- | --- |
| [evaluate.py](evaluate.py) | Line-by-line replay and scoring of each detector on the public scans using the organizers’ evaluation code |
| [src/tipdet/](src/tipdet/) | Detector implementation, neural networks, reconstruction, simulation utilities and evaluation |
| [models/](models/) | Network weights and detector settings (`combined.json`) |
| [scripts/](scripts/) | Setup, simulation, training, calibration, evaluation and figure generation |
| [notebooks/](notebooks/) | Single-scan demonstration (`demo.ipynb`) |
| [docs/](docs/) | Interactive blind-test replay, project summary and video script |
| [notes/](notes/) | Dataset description and technical notes |
| [results/](results/) | Figures, performance metrics and per-scan failure analysis |
| [tests/](tests/) | Causality and reconstruction tests |
| `data/` | Organizers’ package and generated data, excluded from Git |

### Modules in `src/tipdet/`

| Module | Purpose |
| --- | --- |
| [detectors.py](src/tipdet/detectors.py) | Online detectors and alarm logic |
| [model.py](src/tipdet/model.py) | TipNet and EventNet |
| [reconstruct.py](src/tipdet/reconstruct.py) | Radius fitting, surface reconstruction and blind tip reconstruction |
| [demo.py](src/tipdet/demo.py) | Live scan replay |
| [scenes.py](src/tipdet/scenes.py) | Synthetic training surfaces |
| [features.py](src/tipdet/features.py) | Per-line signals |
| [evaluation.py](src/tipdet/evaluation.py) | Streaming and scoring |
| [io.py](src/tipdet/io.py) | Data loading |
| [paths.py](src/tipdet/paths.py) | Data and repository paths |

## Causality and data use

- **Online detection.** At line *y*, the detector uses only lines 0 through *y*.
  The [causality tests](tests/test_causality.py) replace later lines with decoys and
  require identical outputs through the test line. EventNet uses only data available
  at classification time. Only the post-scan radius fit and surface reconstruction
  use the complete image.
- **Training and model selection.** We trained both networks on simulated strips,
  not on the public scans. We fitted the internal detection thresholds on the public
  training set. We compared design variants on the validation set, so it was not an
  independent test set. Official calibration of τ also included the clean validation
  scans, without changing the threshold in this run.
- **Blind testing.** The detector does not use `sample_source` or `sample_category`.
  The organizers omit both metadata fields from the blinded scans.
- **Reproducibility.** We use fixed random seeds and a pinned software environment.
  [The reproduction script](scripts/reproduce.ps1) runs the core evaluation.
  The individual commands above cover the additional analyses and figures.

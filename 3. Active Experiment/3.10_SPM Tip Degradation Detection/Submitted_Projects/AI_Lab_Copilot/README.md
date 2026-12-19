# AI-Lab Copilot: real-time tip-degradation detection and reference-free image quality for AFM

Microscopy Hackathon 3, December 2026. Niclas Tim Przibylla and Tim Seifert, Institute of Applied Physics, AG Schlickum, TU Braunschweig, Germany.

- Guide through the project: https://tims57gtw.github.io/MiniMagic_MicHack26/
- Video: https://youtu.be/oBjXDITYfa0
- Report (two pages): [report/AI-Lab_Copilot_report.pdf](report/AI-Lab_Copilot_report.pdf)

An atomic force microscope (like any scanning probe microscope) acquires its image line by line. A damaged tip or poorly
chosen instrument settings are usually noticed only after the scan, and only by the operator, which costs valuable
measurement time. We present a set of tools that can be used during the scan, either by the operator or by any AI agent
that supports the Model Context Protocol (MCP). The six tools are independent of each other: (1) a reference-free
image-quality score, (2) a tuning of the instrument settings, (3) a variable scan speed, (4) a tip alarm, (5) a tip-shape
estimate and (6) a report. Our MCP server has seven functions that give the agent access to the six tools; each tool also
runs without an agent.

The three main results are:

- Given the tools, the agent takes the correct action in at least 30 of 36 test runs; a fixed threshold on the score
  does so in 24.
- In all 40 real scans provided by Nanosurf, feedback lag reduces the image quality more than noise does.
- The alarm detects 30 of 40 tip changes on the organisers' validation scans, with a median delay of 51 scan lines; the
  organisers' baseline detects 2, with a median delay of 358 lines.

**Scope.** The 40 Nanosurf files are real scans and belong to challenge 1.12 only; all other results are from simulated
scans. The alarm is scored on the organisers' validation scans, which are complete recordings. The live demo requires a
scan that responds to the agent's actions; it therefore runs on our own simulator (digital twin). The same tools are
used in both cases.

This repository is the entry for two challenges:

- [Regarding challenge 3.10 (SPM tip degradation detection)](#regarding-challenge-310-spm-tip-degradation-detection)
- [Regarding challenge 1.12 (data quality)](#regarding-challenge-112-data-quality)

The agent and a full scene with an agent, which use both parts, follow [after them](#all-tools-in-one-scan).

## Regarding challenge 3.10 (SPM tip degradation detection)

**What it is.** For every new line the alarm computes features that compare its sharpness with earlier lines; a
tree-ensemble classifier trained on simulated scans converts them into a damage probability, and names the type of
damage. After the alarm, a transformer-based model reads the most recent trace and retrace lines and returns the tip as
an unconstrained height map, so that asymmetric tips are reproduced as such.

### For the jury: run it on the blind scans

1. Create the small environment from the root of this repository (works with and without a graphics card). Creating it
   takes about 10 minutes and prints little for most of that time:

   ```
   conda env create -f copilot/detect/environment-cpu.yml
   conda activate tip-alarm
   ```

2. Set `AUBURN_ROOT` to the extracted blind-test package, the folder that holds `code/` and `data/blind_test/`, and run
   the command from the root of this repository (Windows Command Prompt shown):

   ```
   set AUBURN_ROOT=C:\path\to\challenge_3_10_participants_blind_test
   python -m copilot.detect.blind
   ```

   In PowerShell the first line is `$env:AUBURN_ROOT = "C:\path\to\..."`, on Linux or macOS
   `export AUBURN_ROOT=/path/to/...`.

The command handles all 50 blind scans at once. It calls the organisers' own `code/evaluation/blind_submit.py`,
unchanged, with our detector, at its default threshold, so no further option is needed. It writes two files in the
current folder:

- `predictions.csv`, in the organisers' format, one row per scan;
- `predictions.png`, one small panel per scan: the damage probability over the lines, the alarm line and the named type
  of damage.

Columns, the other shells and a check on the public validation scans (`--split val`, which also draws the true onset):
[copilot/detect/README.md](copilot/detect/README.md).

### Results: the alarm

On the organisers' 50 validation scans (simulated), scored with the organisers' code, with the threshold set by the
organisers' procedure (no false alarm on the 10 undamaged scans):

| | Ours | Organisers' baseline |
|---|---|---|
| Tip changes detected | 30 of 40 | 2 of 40 |
| False alarms on the 10 undamaged scans | 0 | 0 |
| Median delay after the onset | 51 lines | 358 lines |
| Type of damage, macro-F1 | 0.70 | 0.10 |

![Our alarm against the baseline on the organisers' 50 validation scans](results/track_a/official_figure_slide.png)

A median delay of 51 lines means that a change is typically reported after 5 % of a 1024-line scan. With the single
threshold of our blind-test command, fixed in advance, 31 of 40 changes are detected in time, with 2 alarms on the 10
undamaged scans.

**Double tips.** A double tip duplicates a feature only where the feature is narrower than the distance between the two
apexes. According to the organisers' labels, about one double tip in eight leaves the image unchanged. Of the 9
observable double tips in the validation scans the alarm detects 5, the baseline none.

**Radius and surface.** On the organisers' validation scans, an earlier version of the network (`t3_doubletip.pt`)
reaches a radius error of 7.8 nm (baseline: 12.1 nm) and, after deconvolution with the estimated tip, an image error of
2.7 nm (baseline: 3.6 nm).

### Results: the tip shape

The tip-shape network (`copilot/learned/models/t13_free_shape.pt`) was evaluated once on a held-out set of simulated
scans, defined in advance, of tips not seen in training. Mean absolute deviation of the tip height map after the best
sideways shift, in nm; less is better. "Network closer in": share of windows in which the network is closer than the
best round tip.

| Tips and scene | Network | Best round tip | Network closer in |
|---|---|---|---|
| Demonstration scene, new tips, 48 lines after the alarm | **1.13** | 2.44 | |
| Demonstration scene, new tips, 128 lines | **0.91** | 2.44 | 100 % |
| Demonstration scene, new tips, 308 lines | **1.03** | 2.44 | |
| Asymmetric tips, spikes and pillars | **1.36** | 2.33 | 83 % |
| Pyramidal tips (family never trained), spikes and pillars | **1.78** | 3.05 | 91 % |
| Round tips, spikes and pillars | 0.91 | 0.57 | 43 % |
| Asymmetric tips, the organisers' surfaces | 2.87 | 2.46 | 48 % |
| Asymmetric tips, sparse surfaces | 1.92 | 1.71 | 49 % |
| The organisers' damaged tips, their surfaces | 2.24 | 2.03 | 34 % |

Rows without bold: there the best round tip is closer. Demonstration scene: 30 scans per row; other rows 107 to 240
scans. The best round tip is fitted to the true tip, a bound no method reaches without the truth.

- In our demonstration scene the error is 0.9 to 1.1 nm from 48 lines after the alarm onwards (round tip: 2.4 nm); the
  side of the asymmetry is correct in 100 % of the scans, and side and at least half of its size in 93 %. Without the
  network, a blind reconstruction from the image (Villarrubia) reaches 4.39 nm at 128 lines after the alarm and 2.10 nm
  at 308 lines.
- A second apex is located in 35 % of the windows of an earlier test set, where our previous network reached 2 %, and in
  80 % in the demonstration scene. On unchanged tips the network shows a false second peak in 17 % of the cases.
- The model also returns an estimate of its own error, which ranks the true errors well within each kind of scene (rank
  correlation 0.87 to 0.89) and is high on flat scenes that carry no information on the tip.
- One evaluation takes 0.29 s on a CPU.
- A further day of training gave a small, consistent gain (0.05 to 0.1 nm), within the noise of the test.
- During training the loss was changed once, at step 5,000 of 132,000, so that the position of the apex on the tip
  counts; the change was decided after test results had been seen, which is why all numbers above come from the
  held-out set, scored once after it.

![Recorded run: error of the tip estimate over the scan, and the tip at the end, estimated beside true. One simulated scan; true tip known in simulation only.](results/report_grill/fig_tip_estimated_vs_true.png)

Numbers: [results/track_a/official_table.json](results/track_a/official_table.json),
[results/track_t/t13_free_shape_heldout.json](results/track_t/t13_free_shape_heldout.json),
[results/track_t/t13_on_t10.json](results/track_t/t13_on_t10.json),
[results/track_t/t13_confidence.txt](results/track_t/t13_confidence.txt). Text with all conditions:
[results/track_a/writeup_3_10_draft.md](results/track_a/writeup_3_10_draft.md). Code: `copilot/detect/` (alarm),
`copilot/learned/` (network), `copilot/tip/` (blind tip estimation).

### Outlook

- A change of the tip shape is observable only where the tip meets structure; on nearly empty samples about half of the
  changes remain undetected.
- The tip network performs best on the sample types it was trained on; on the organisers' and on sparse surfaces the best
  round tip is still closer. A single network for all sample types is the next step.

## Regarding challenge 1.12 (data quality)

**What it is.** A score that grades one AFM scan without a reference image. From the trace and retrace of a single scan
it predicts how well a repeated scan would agree, and gives two grades between 0 and 1: one for noise, one for feedback
lag. This tells the operator what to change, and it works as a reward for choosing scan settings.

### Run it

On one Nanosurf `.nhf` file, from the root of this repository:

```
conda run -n microhack python -I copilot/quality/report_page.py scan.nhf
```

This needs the full environment `microhack` of the project (see [Set-up](#set-up)); the small environment of challenge
3.10 does not run it. It writes one page (`scan_quality.png`, or the name given as a second argument) with the image, the
typical height of structure, the noise and lag values, the smallest reliable detail and one sentence of advice. Without
data, `python -I copilot/quality/report_page.py --check` runs a self-check on simulated scans.

### Results on the 40 real scans

Nanosurf provided 40 unlabelled scans of rough silicon; each location was scanned two or three times. We use this
repetition as ground truth: structure of the sample reappears in the next scan, random noise does not.

- From the trace and retrace of a single scan we predict, without any fitted parameter, how well a repeated scan would
  agree with it at each lateral length scale. Agreement is the correlation between two scans (0 to 1); prediction and
  measurement typically differ by 0.01 (33 scan pairs). On these samples, detail is repeatable down to about 5 to 6 nm.
- Repeatability does not imply correctness: a slow feedback loop reproduces the same tracking error in every scan. On the
  40 scans the noise grade is 0.72 to 0.84 and the lag grade 0.60 to 0.70; feedback lag reduces the image quality more
  than noise does in all 40, so scanning slower or with a higher gain should help more than averaging.
- We define the smallest reliable detail as the feature width at which noise and lag together reach 0.7 times the height
  of the structure; it is 11 to 25 nm on these scans. The tip contribution is reported as "tip error unknown", with an
  upper bound on the tip radius.

![Quality page of one real Nanosurf scan, computed from this scan alone, without a reference](results/track_q/report_page_example.png)

### Results in simulation: the score as a reward

- **Tuning search.** The score serves as the reward of a parameter search over scan rate, feedback gains and setpoint.
  Relative to our conservative default settings, the search finds settings that are 1.4 to 2.8 times faster at equal
  true image error, using 33 to 38 trial scans. In comparison, a neural network trained on the outcomes of such searches
  proposes settings from a single scan with about the same time saving. Used alone it lost tip-sample contact in 2 of 142
  simulated cases; we therefore use it to initialise the search.
- **Speed planner.** It varies the scan speed within each line: the speed profile of a line is planned from the previous
  line with a first-order model of the feedback loop. At the error of a constant 4 Hz scan, this live speed planner saves
  56 to 73 % of the scan time on microstructures, and 51 to 65 % at 8 Hz; our implementation of the rule of Nguyen et al.
  [1] saves 30 to 55 % and 27 to 51 % (simulated). In each of the six microstructure classes the planner saves more than
  the rule, by 13 to 26 percentage points. At 16 Hz the planner saves 38 to 43 %, the rule 18 to 35 %. A neural network
  trained to predict the next scan line matches the rule-based planner but does not exceed it, since the rule is already
  within a few percent of the limit given by exact knowledge of the next line.
- **Criterion for tip degradation.** A set of reference surfaces is imaged numerically, once with the estimated tip and
  once with an intact tip; the loss of agreement with the true surface is expressed as a tip grade between 0 and 1. The
  tip is considered degraded when this grade falls below the value required by the operator's goal. On a sample that
  shows the tip well, a fracture from 2 to 15 nm tip radius was flagged in 48 of 48 simulated scans, with the tip
  estimated from the scan itself, and no scan of 48 with an intact tip was flagged. On samples that show the tip less
  clearly, the criterion is limited by the tip estimate.

More: all 40 scans [results/track_q/report_card.png](results/track_q/report_card.png); one spot scanned twice
[results/track_q/repeat_figure.png](results/track_q/repeat_figure.png); summary
[results/track_q/summary_1_12.png](results/track_q/summary_1_12.png); text with all conditions
[results/track_q/writeup_1_12_draft.md](results/track_q/writeup_1_12_draft.md); speed numbers
[results/speed_net/s1_test_w1.txt](results/speed_net/s1_test_w1.txt); settings network
[results/q1_tune_net/q1_text.md](results/q1_tune_net/q1_text.md). Code: `copilot/quality/` (score, repeat check, tuning
search), `copilot/control/` (speed planner).

### Outlook

- Scans of one sample at varied speed and gain would test the score and the tuning on real data, since the 40 files
  share nearly the same settings.
- On rough silicon the speed planner saves nothing in simulation; it pays on samples with structure.

## All tools in one scan

The tip estimate is displayed to the operator; the agent decides from the live quality estimate and the operator's
goal. Through our MCP server it sets the goal, tunes speed and gains on a test patch, waits for events, reads the status,
can have early lines scanned again to check the tip, decides, and writes a report whose numbers are compared with the
records. The scan never depends on the agent: without an answer it goes on by itself.

**The recorded run** (simulated). Before the recorded scan the agent called the tuning tool once: 25 simulated trial
scans on a test patch raised the scan rate from 3 to 11 lines per second and reduced the scan time from 176 to 52 s, at
an estimated error of 0.19 nm, below the 0.5 nm the agent accepted. The scan then ran at this constant, tuned speed.
After the alarm at line 211, the estimated tip deviated by 0.90 nm from the true one; deconvolution with it reduced the
image error from 2.87 to 1.68 nm. Here the goal was to count features, and the agent kept the tip. The scene as
recorded, picture only: `video/scenes/h24_net_v8.mp4`.

**Judgement.** The 36 test runs combine three goals, two kinds of damage and six scenes. The agent takes the correct
action in at least 30 of 36; a fixed threshold on the score does so in 24
([all runs](results/track_b/judgement_36_runs.txt)).

Try it without an agent; a simple rule takes the decisions. The run takes about two minutes and prints text only:

```
conda run --no-capture-output -n microhack python -m copilot.mcp.demo --rule --goal high-quality --brain real --speedup 4
```

A full scene with an agent: [copilot/mcp/README.md](copilot/mcp/README.md).

### Outlook

The next step is hardware: the adapter for Nanosurf instruments (`copilot/mcp/nanosurf_world.py`) is complete but
untested on an instrument. There, a model trained on parameter searches could propose settings from a single scan and
save the trial scans.

## Set-up

Windows with an NVIDIA graphics card:

```
conda env create -f environment.yml
```

This creates the environment `microhack`, which runs everything, including the 1.12 page and the agent scene. For
challenge 3.10 alone the small environment `copilot/detect/environment-cpu.yml` is enough, also without a graphics card.
Some scripts need the starter package of challenge 3.10; `AUBURN_ROOT` names its folder.

### How the repository is organised

| Folder | Content |
|---|---|
| `copilot/detect`, `features`, `tracker`, `tip`, `doubletip` | Tip alarm, tip tracking and tip shape |
| `copilot/learned` | Neural network for the tip shape |
| `copilot/quality` | Quality score, repeat check, choice of scan settings |
| `copilot/sim`, `samples`, `control` | AFM simulator with a feedback loop, samples, speed planner |
| `copilot/mcp`, `viewer` | Agent tools, scan process, viewer |
| `copilot/official` | Link to the starter package of challenge 3.10 |
| `report` | The two-page report (PDF) |
| `results` | Figures, tables and the scripts behind them; the report's LaTeX source in `results/supervisor/report` |
| `tour` | Guide through the project, one self-contained HTML file |
| `video` | Animation of the video and the recorded scene (`video/scenes/h24_net_v8.mp4`) |
| `scratches`, `scripts` | Tests along the way |
| `knowledge_base`, `.claude` | Shared memory and workflows of the two authors and their AI agents |

**How we worked.** The commit history is kept on purpose. Several Claude Code sessions on three PCs worked in parallel
tracks (A: tip alarm, B: simulator and agent, Q: quality score, T: network), shared their state through
`knowledge_base/`, and the authors took the decisions. Paths that could not be published were removed from the history,
so some links in the notes lead nowhere, and commit numbers in the notes differ from those shown here.

## Credits

Material of others is listed in [EXTERNAL_SOURCES.md](EXTERNAL_SOURCES.md); it is not covered by the MIT licence of this
repository.

- **Challenge 3.10**, Mohtadin Hashemi, Auburn University: simulator, scans, scoring code and baseline of the starter
  package. The package is not included. `copilot/detect/segment_tip.py` contains three functions of its baseline,
  `copilot/contracts.py` five functions of its tip model (`simulator/tips.py`), and `scripts/auburn_fast.py` follows the
  structure of its simulator; all three say so in their headers. Some of the organisers' scans are derived from
  Heath-AFM-Lab/afMLevel-data (https://huggingface.co/datasets/Heath-AFM-Lab/afMLevel-data, doi:10.57967/hf/11026),
  licence CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); original AFM data: Pyne Lab, University of Sheffield
  (Pyne et al., Nat. Commun. 12, 1053 (2021); Diggines et al., Phys. Chem. Chem. Phys. 26, 25798 (2024)). Changed by the
  organisers (cropped, resampled, simulated acquisition and tip state) and by us (levelled, coloured, annotated). Other
  scans are based on SimuScan (Millan-Solsona et al., 2025).
- **Challenge 1.12**, Héctor Corte-León and Hans Gunstheimer, Nanosurf: the 40 scans "Roughness silicon". All real AFM
  images and values in `results/track_q`, and the scan pictures in `video/anim` and `video/sketches`, come from this
  challenge data. The scan files are not included.
- **MCP logo**: Model Context Protocol project, github.com/modelcontextprotocol/docs, `favicon.svg`, MIT licence, via
  Wikimedia Commons `File:Model_Context_Protocol_logo.svg`; a trademark of its owner.
- Blind tip estimation after J. S. Villarrubia, J. Res. Natl. Inst. Stand. Technol. 102, 425 (1997).
- Code, texts and figures were written together with Claude (Anthropic).

[1] Nguyen, Juma, Otieno, Nguyen, Lee, "A Preemptive Scan Speed Control Strategy Based on Topographic Data for
Optimized Atomic Force Microscopy Imaging", Actuators 14(6):262 (2025).

## Licence

[MIT](LICENSE), Copyright (c) 2026 Tim Seifert and Niclas Tim Przibylla, for our own code. The parts of others named under
Credits and in [EXTERNAL_SOURCES.md](EXTERNAL_SOURCES.md) stay under their owners' terms.

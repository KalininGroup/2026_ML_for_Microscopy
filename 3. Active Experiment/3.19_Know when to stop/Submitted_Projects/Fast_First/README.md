# Fast first, slow if unsure

**[Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/), Problem 3.19 "Know when to stop"** · Alexander Granlund, Bogdan Olsson · Chalmers University of Technology (student team)

We measure the **eutectic-carbide area fraction** in SEM photos of high-chromium cast iron, and decide for each region whether the cheap fast BSE photo is good enough or the slow one is worth buying. With one slow photo per specimen (3 of 12), chosen by two warning lights from the fast photo, the error is **5.29 percentage points**, against 8.59 for random picks of the same size and 9.95 for never buying one. Each specimen is held out in turn.

**Where to look:** the [2-minute video](https://www.youtube.com/watch?v=jisyZ7J47xI) · the 2-page summary [report/summary_simple.md](report/summary_simple.md) · every number in [figures/results_table.md](figures/results_table.md) · our method and how to run it [below](#our-method-team-submission) · the reasoning behind each choice in [DECISIONS.md](DECISIONS.md).
The 2-minute video's script is [report/video_script_simple.md](report/video_script_simple.md), and our SEM and material notes are in [notes/](notes/).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alexander-Granlund/michack3-reliable-sem/blob/main/notebooks/01_getting_started.ipynb) **or [run locally](#run-locally)**

The Colab notebook runs the starter's baseline only. To run our method, set up the project [locally](#run-locally) and use the commands under [Our method](#our-method-team-submission).

## Our method (team submission)

**In one line:** measure the carbide on the cheap fast BSE photo; if one of two warning lights is on, buy the slow BSE photo and measure again with a second clue (smoothness).

```
fast BSE photo ──► darkness only (blur + Otsu) ──► warning lights ──► calm?    ──► accept fast answer
                                                   (nudge test,       worried? ──► slow BSE photo ──► darkness + smoothness
                                                    two methods disagree)
```

We tested two ways to decide which slow photos to buy:

- **Trust rule** (the picture above): one region at a time. Buy the slow photo if a warning light is above its limit. The limits are picked on the training specimens.
- **Worry order:** look at the fast photos of all 4 regions of a specimen first, then buy the slow photo for the most worrying one (worry = the bigger of the two lights).

Results (specimen held out, settings picked on the other two specimens only; mean error in percentage points, pp):

| Policy | Slow photos | Beam time (µs/pixel) | Mean error | Random pick, same number of slow photos | Wrong stops (>5 pp off) |
|---|---:|---:|---:|---:|---:|
| Training-average guess (starter's bar to beat) | 0 / 12 | – | 14.26 | – | 100% |
| Always fast, darkness only | 0 / 12 | 0.40 | 9.95 | – | 58% |
| **Worry order, 1 slow photo per specimen** | **3 / 12** | **2.90** | **5.29** | 8.59 | 50% |
| Trust rule, one region at a time | 7 / 12 | 6.23 | 6.03 | 7.61 | 50% |
| Always slow, darkness + smoothness | 12 / 12 | 10.40 | 4.52 | – | 17% |

Every region gets an answer (coverage 100%). All policies, including the starter's: [figures/results_table.md](figures/results_table.md).

![Mean error against beam time, ours and the starter's, with random picks for comparison](figures/tradeoff.png)

**Known limits**

- Smooth austenite (another form of the metal) fools us, even on the slow photo. In AsCast it fools the smoothness clue. In Q980_0h_WC it is also fairly dark, so there it mostly fools the darkness clue. Two slow answers are more than 10 pp off (13.0 and 10.6), and one of them was only 0.1 pp off with the fast photo.
- With 1 slow photo per specimen, only 2 of the 64 possible random picks are better than ours. With more slow photos our advantage is smaller: for the trust rule, 8 of 24 random picks are better.
- The lights find the biggest mistakes, not all of them. With 3 slow photos, half of the answers are still more than 5 pp off, about the same as for random picks (48%).
- We found no reliable signal to *give up* (abstain), so every region gets an answer, even a wrong one.
- There are only 3 specimens. The settings never see the hidden specimen, but we designed the method after looking at numbers from all 12 regions, so the results may be a little optimistic.

Full reasoning, numbers and caveats: [DECISIONS.md](DECISIONS.md). Physics notes: [notes/](notes/). Figures: [figures/](figures/).

**Run it** (from the repository root, after the clone, environment and `pip install` lines under [Run locally](#run-locally) and `python scripts/download_data.py`):

```bash
python scripts/measure_darkness.py            # step 2: fast photo, darkness only
python scripts/measure_dark_smooth.py bse_high # step 3: slow photo, darkness + smoothness
python scripts/trust_rule.py                  # step 6: the trust rule, one region at a time
python scripts/trust_budget_curve.py          # step 8: error vs number of slow photos, vs random
python scripts/save_trust_results.py          # step 9: results in the starter format (for figures/)
python -m pytest                              # tests, including: the hidden answers cannot change our decisions
```

This takes about 6 minutes. The trust scripts print one line and then stay quiet for up to 2 minutes; they are not stuck. In their output, `always_low` = always fast, `always_high` = always slow, `worry_top1` = worry order with 1 slow photo per specimen. To remake the figures and tables, follow [figures/README.md](figures/README.md).

**Code we did not write:** this repository is a fork of the challenge starter [DL4EM/michack3-reliable-sem](https://github.com/DL4EM/michack3-reliable-sem) (MIT). We reuse its data downloader, `normalize`, `otsu` and `summarize`; all `scripts/measure_*`, `scripts/trust_*`, `scripts/check_*`, `scripts/se_fix_*`, `scripts/show_views.py`, `scripts/save_trust_results.py` and `scripts/plots_*` are ours. One idea in them is also the starter's: our nudge light moves the cut-off by ±0.04, like the `stability` feature in its quality gate (`src/reliable_sem/core.py`). We do it on the blurred photo and use the result directly as a warning. The "two methods disagree" light is our own addition. Written with help from AI assistants (Claude, Gemini). Dataset: Bachmann et al., HCCI dataset, Zenodo, DOI [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379) (CC BY 4.0). The microscope photos in [figures/](figures/) are crops from that dataset, with our outlines, colours and labels added.

### What we tried that didn't work

- **Giving up (abstaining).** After the slow photo there is no better photo to buy, so we wanted to say "don't trust this one". Neither of the two warning lights we tried could tell good slow answers from bad ones: the loudest warning was on a very good answer (2.1 pp off), and the two worst answers (10.6 and 13.0 pp off) got about the same medium warnings as good ones.
- **The SE photo as a third clue.** Worse: 4.99 pp instead of 4.52 pp with every slow photo bought.
- **The SE veto** (erase the spots that are brightest in the SE photo, to remove smooth austenite). It looked good at first (4.52 → 3.06 pp) but was not robust. With one training region left out, it was worse than no veto (4.89 against 4.51 pp). In two of the three specimens, an SE photo put in the wrong place worked about as well as the right one. It only clearly removed austenite in one region, so we left it out.

Details: [DECISIONS.md](DECISIONS.md), entries "Give up" and "SE fix" of Dec 16.

## The challenge (from the starter repository)

*The rest of this README is the challenge text and setup of the [starter repository](https://github.com/DL4EM/michack3-reliable-sem), with our clone address and credits filled in. The question it asks: can an SEM workflow tell when a microstructure measurement is reliable, and when another image would help?*

### The scientific problem

High-chromium cast iron contains hard carbides within a metallic matrix. Carbide amount and morphology, together with the matrix, influence its response to abrasive wear; measuring these features is part of understanding the material. See, for example, [this study of carbide fraction and wear](https://doi.org/10.1016/j.wear.2022.204312). Here the measurement is deliberately specific: **what fraction of the imaged area is occupied by eutectic carbides?** A segmentation turns that question into a number by counting carbide pixels. The challenge concerns this two-dimensional measurement, rather than predicting wear resistance or inferring a bulk volume fraction from a single crop.

That apparently simple measurement depends on how the image was acquired. Secondary-electron (**SE**) and backscattered-electron (**BSE**) images provide different contrast, while dwell time changes how long the beam samples each pixel. A low-dwell image may already contain enough information to estimate area fraction, or it may make a phase boundary difficult to distinguish. A high-dwell image can help, but clearer appearance does not guarantee a more accurate segmentation. Changes in specimen state and etching also affect the image. A threshold or learned model that works on one specimen can therefore give a plausible-looking, systematically wrong result on another.

The first question is whether a method can recognise such errors from the image it has actually seen. Its confidence should reflect uncertainty in the **carbide fraction**, which is not necessarily the same as uncertainty in every boundary pixel. Small boundary errors can cancel in the fraction, while a consistent bias over a large region can seriously distort it. This makes transfer across specimens central: a confidence score learned on familiar images is useful only if it still identifies unreliable measurements on a held-out specimen. The starter evaluates this by keeping every view and crop of a specimen together.

The [public HCCI dataset](https://doi.org/10.5281/zenodo.21931379) makes a second question accessible: **when would another observation help?** It contains registered images of the same regions under different conditions, so the underlying region stays fixed as the observation changes. A method starts with low-dwell BSE and may request high-dwell BSE, low-dwell SE, or high-dwell SE. It can then revise its estimate, accept the measurement, or abstain. This recorded-observation replay lets teams investigate acquisition decisions without access to a microscope. Each requested view carries a dwell-based cost; the experiment compares information gained against that cost.

Teams can explore whether detector agreement exposes unreliable measurements, whether an uncertainty estimate predicts which regions benefit from high dwell, or whether complementary SE contrast resolves errors that more BSE signal does not. Better segmentation may also make the first image sufficient more often. These are open questions in this subset: the [starter quality gate](docs/baseline-results.md) does not outperform random upgrades, although some individual regions improve with high dwell. A useful result should explain which measurements became more reliable, where additional observations helped, and where the method still needed to abstain.

### What to build

Build a method that returns a carbide-area fraction, a confidence or reliability estimate, and a decision to **accept, request another view, or abstain**. A segmentation is a useful explanation of the measurement; a direct fraction predictor is also possible. You can focus on better measurement and confidence first, then use the replay interface to add acquisition decisions.

The starter provides fitted-threshold and Otsu segmentation, observation replay, and five controls: training mean, always low, always high, equal-budget random upgrades and a learned quality gate. Compare your method across the three specimen-held-out folds. Report fraction error in percentage points against acquisition cost and **accepted coverage**—the fraction of regions for which your method accepts a measurement. Include examples of helpful extra views and confident errors, so the tradeoff is understandable beyond a single score.

The reference masks are approximate annotations, and only three specimens are available. The cost uses dwell time and crop size; it is a comparison within replay, not a measurement of instrument time or electron dose. Keep these limits visible when interpreting results. The [evaluation protocol](docs/evaluation.md) defines the splits, costs and scoring, and the [data guide](data/README.md) describes the annotations.

Your deliverable is a runnable method, an error–cost–coverage plot and a short explanation of the findings. The starter writes `roi_results.csv`, `summary.json` and notebook plots. See the [challenge](docs/challenge.md) and [three-day plan](docs/plan.md) for further guidance.

### Start here

Both routes use the same notebook. The baseline runs on CPU; no laptop GPU is needed.

#### Google Colab

Click **Open in Colab** above, choose **File → Save a copy in Drive**, then **Runtime → Run all**. Setup and dependencies are automatic. The first run uses a small synthetic dataset and produces measurements, plots and a results ZIP.

For the experimental data, set `USE_PUBLIC_DATA = True` and rerun from that cell. The notebook downloads the **48-image subset (~290 MiB)** and prepares it automatically. Allow at least 1 GB of runtime disk space.

For a neural-network extension, select **Runtime → Change runtime type → GPU** and rerun setup. GPU availability varies; the supplied NumPy/SciPy baseline stays on CPU. Save the notebook and export results before the session ends. See [the Colab guide](docs/colab.md).

#### Run locally

Use Python 3.10 or newer:

```bash
git clone https://github.com/Alexander-Granlund/michack3-reliable-sem.git
cd michack3-reliable-sem
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/01_getting_started.ipynb
```

On Windows PowerShell, use `py -m venv .venv` and `.venv\Scripts\Activate.ps1` for the environment steps. If PowerShell says "running scripts is disabled on this system", open the Command Prompt (`cmd`) instead and run `.venv\Scripts\activate.bat`. Run the notebook cells in order.

For the command-line demo, run from the activated environment in the repository root:

```bash
python scripts/make_demo.py
python scripts/run_baseline.py --data data/demo --output results/demo --abstain
```

### Public data

The [HCCI dataset](https://doi.org/10.5281/zenodo.21931379) provides matched SEM views of the same regions. This starter selects **12 regions × SE/BSE × low/high dwell**, from three specimens imaged with a Helios NanoLab at 10 kV. The downloader checks alignment and shared reference masks, then applies the same central 1024 × 1024 crop to every view and label.

To download and run from the terminal:

```bash
python scripts/download_data.py
python scripts/run_baseline.py --data data/processed --output results/public --abstain
python scripts/run_baseline.py --data data/processed --output results/public_otsu --method otsu --abstain
```

The downloader retrieves selected members of the 4.3 GB source archive using HTTP Range. It stops if the server refuses partial retrieval. For an existing archive, use `python scripts/download_data.py --archive '/path/to/HCCI Dataset .zip'`. See [the data guide](data/README.md) for integrity checks, preprocessing and full-frame options.

### Data and code rights

Code: [MIT](LICENSE), both the starter's (© MicHack3 challenge contributors) and our additions (© Alexander Granlund and Bogdan Olsson). Dataset: **CC BY 4.0**, © its original creators. Cite Bachmann, Stiefel, Müller and Mücklich, *A Systematically Designed Open-Access SEM Dataset and Robustness Benchmark for Machine Learning-Based Microstructure Segmentation: A High-Chromium Cast Iron Case Study*, Zenodo v1, DOI [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379). Dataset rights are separate from the code license.

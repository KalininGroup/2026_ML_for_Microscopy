# Twist or drift?

**When can a tunnelling map identify a graphene twist angle?**

Ricardo Fitas · Machine Learning for Microscopy Hackathon 3 · [Cascade Hunters, challenge 2.3](https://github.com/omniscale-ai/cascade-hunters)

[Two-page paper](Twist-or-drift.pdf) · [Text version](WRITEUP.md) · [Task 2 predictions](results/predictions.csv) · [Task 3 predictions](real_predictions.csv) · [Quick notebook](quickstart.ipynb) · [Methods](METHODS.md) · [Reproduction guide](REPRODUCE.md) · [Sources and contributions](NOTICE.md)

We fitted the measurement process together with the material. The fit recovered every generating parameter triple on the labelled development split and two fresh simulation audits. Then we cropped **one noiseless reference map**. The best twist angle changed in **177 of 196** overlapping windows. Two controls generated from the candidate library changed in none.

![Each cell is a measurement window. The CT-QMC reference changes its best-fitting angle across 177 windows. Matched IPT controls at 1.04 and 1.06 degrees keep their angles.](visuals/windows.svg)

[Download the interactive experiment](https://github.com/ricardofitas/twist-or-drift/raw/refs/heads/main/demo/explore.html) and open it locally in a browser. It works offline. Compare a wide survey with the exact pixels inside a smaller window, change the simulated material and check what happens when the gate calibration moves. [Window results](results/pairs/windows.json) and [matched controls](results/pairs/matched_crops.json) are included.

Try **Compare detectors** in the same file. The interactive controls show the initial detector study. The [later test of 405,504 pairs](limit/README.md) uses a different, fixed survey rule. Move the decision threshold and compare false alarms with true detections. Changing the assumed physical model makes a good ranker fail. Training on both models repairs much of that failure. A new physical model can still defeat the detector.

## Reproduce the two tables

With Python 3.12 and Git on Linux, run these commands from the repository root. The default path uses only a CPU. It downloads the pinned public inputs, checks their hashes, removes reported angle fields from the fitting view, refits the spectra and compares both output tables with the archived predictions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --task both --download --out work/review --workers 2
```

The two outputs are `work/review/predictions.csv` and `work/review/real_predictions.csv`. Use a new directory for each run. A complete CPU fit can take tens of minutes or longer. For the 240 pseudo-experiments only use `--task scored`. For the four measured scans only use `--task real`. For a data directory already checked out at the pinned revision use `--data /absolute/path/to/data` in place of `--download`. The real-data uncertainty calculation reads saved calibration summaries. The [full guide](REPRODUCE.md) explains how to rebuild them.

For a **quick check without installing packages or downloading data**, run `python3 verify.py`. It verifies file integrity and recomputes comparison metrics from the included records. It does not refit spectra.

## What the evidence supports

### 1 · Compare the cascades

At the same assumed material point, the approximate perturbation solver (IPT) leaves the pinned window earlier than continuous-time quantum Monte Carlo (CT-QMC) in three of four electron-side intervals. The location of the largest jump in peak energy can give a different ordering. In Wong's data the strongest peak can switch between opposite edges of the available bias range. We mark such jumps as censored.

[Feature measurements](results/real/features.json) · [Definitions](src/chreal/features.py) · [Optical and thermodynamic controls](docs/OPTICS.md) · [Solver comparison](results/transfer_model/summary.json)

### 2 · Identify simulated materials

The challenge score is a weighted near-hit rate. Exact recovery requires the correct twist, dielectric constant and tunnelling ratio together. The official development set was available for development. Both separate audits use new measurement draws and the same public simulator and library of 86 materials.

| Evaluation | Maps | Supplied baseline | Joint fit | Exact triples, joint fit |
|---|---:|---:|---:|---:|
| [Official development](results/metrics.json) | 60 | 0.8333 | 1.0000 | 60 |
| [First audit](audit/audit.json) | 1,032 | 0.8304 | 1.0000 | 1,032 |
| [Fresh confirmation](audit/confirm.json) | 1,032 | 0.8503 | 1.0000 | 1,032 |
| [Official blind set](results/predictions.csv) | 240 | 0.842, published by organisers | Unknown | Unknown |

The [15 December revision](https://huggingface.co/datasets/omniscale-ai/cascade-hunters/commit/1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc) replaced the test draw and its IDs. All [1,200 test input files and 240 IDs](audit/latest_test.json) were checked at that revision. We have no hidden answers. [Agreement between predictors](audit/agreement.json) cannot establish a test score.

### 3 · Explore real samples

The estimate for each scan is the average over block-resampled fits. The primary table was locked before the fitting agent received the reference angles. The project had earlier exploratory exposure to these devices. See the [timeline](results/real/TIMELINE.json) and [prior-work disclosure](NOTICE.md).

| Device | Survey | Finer scan | Published reference |
|---|---:|---:|---:|
| Wong | 1.0249° | 1.0118° | 1.06° |
| Oh | 1.0367° | 1.0640° | 1.13° |

The four-scan mean absolute error is 0.06065°. A constant 1.05° gives 0.045°. The original library ends at 1.10°. Extending the library did lower held-out spectral loss in some fits, but on Oh the new joint optimum moved down to 0.96°. Better pixel prediction alone cannot validate a material parameter.

[Locked fit](results/real/blind_fit.json) · [Reference comparison](results/real/measured_comparison.json) · [Which pixels drive the fit?](results/allocation/summary.json) · [Test of the simulator](results/rank/summary.json)

### Can we detect a change more reliably?

On intermediate angle solutions across 11 reserved parameter families, direct registration raised mean within-family ROC area from 0.809 to 0.996 against unchanged controls. Its advantage depends on which alternatives count as negatives. A change in the dielectric constant or tunnelling ratio can disturb a spectrum more than the chosen 0.02° step.

We trained a paired classifier on all eight combinations of the three changes. Across 12 families with previously unseen dielectric constants and ratios, its conditional ROC area rose from 0.610 for single-change training to **0.952**. Profiling joint physical transitions gave 0.630. A pooled threshold targeting 5% false positives reached 20.9% in the hardest condition. Both ranking and operating errors matter.

[Paired experiment](study/PRIMARY_PROTOCOL.md) · [Held-out angles](results/intermediate/confirm_endpoints.json) · [Simultaneous changes](results/simultaneous/test/results.json) · [Follow-up calibration protocol](risk/PLAN.md)

### Can a confident answer be wrong?

Yes. The [margin test](results/warnings/trust.json) keeps 893 of 1,536 disjoint off-grid tiles. Of the retained estimates 296 miss by more than 0.02°. On real measurements a [solver correction](portability/README.md) reduces the mean angle error but reverses the order of the two devices. The prespecified checks reject the correction.

We varied the solver itself in two separate experiments.

- Changing the interaction model reduced conditional ROC area to 0.507 on HF2. [Two-field training](results/rescue/summary.json) raised it to 0.887 at a fixed training budget. On fresh draws, [choosing the detector from the survey](results/selector/summary.json) raised the two-field minimum from 0.892 to 0.933. The same choice gave just 0.758 on the [omitted third field](results/third/summary.json).
- Reversing the [numerical sweep](results/direction/summary.json) can change the spectrum at the same material parameters. With angle fixed and other material parameters changing, the [false alarm rate](results/path_effect/summary.json) rose from 3.95% to 24.42% when the second scan used a reversed sweep instead of a different initialization in the same direction. These rates are properties of simulations. No claim about physical hysteresis follows.

### Which detector should a survey select?

Once all three physical models were available for training, [direct three-field training](results/triad/summary.json) and a [three-way survey selector](results/specialists/summary.json) missed their planned targets. The latter identified HF2 reliably but confused HF and LMF. A [two-choice rule](risk/BINARY.md) assigns both to the same detector.

On **50,688 simulated pairs**, the worst native conditional ROC area across LMF, HF2 and HF rose from 0.889 for the four-bank average to **0.931**. The paired 95% family interval for the improvement runs from 0.028 to 0.075. On a uniform grid the interval includes zero. A [second GPU run](results/binary/hardware.json) changed zero threshold decisions. These were fresh acquisitions of familiar materials. The three fields had been seen during training.

### How many false alarms remain?

We also asked how much a different decision threshold could help. On the reversed path, even choosing the threshold with the true answers in hand retained only **8.04%** of changes for the original detector if false calls had to stay within 5% for both unchanged material and the average of three changed backgrounds. This [empirical ceiling](safeguard/SUMMARY.md) concerns fixed scores on this test. An [independent count](replicate/rate_certificate.py) checks all 24 bounds with integer weights.

Combining [two scores on one observation](duo/README.md) did little to fix this. We also [retrained both banks](risk/MIXPATH.md), withholding every 1.04° and 1.06° vertex. On the reversed path, training with both directions reduced false alarms for stable material from 22.2% to 1.0%. The adapted detector retained only 12.5% sensitivity in the three changed backgrounds. [See the six-family comparison](results/mixpath/summary.json).

After calibration on previous observations, the two-choice detector met the 5% false alarm and 50% sensitivity targets in **11 of 12** native settings. The remaining rate was 5.21%. With [2.5 times the target noise](results/noise/summary.json), the same setting missed the target again. The ranking gain over pooling persisted on new acquisitions. Both noise levels were [repeated on another GPU](results/noise_repeat/summary.json).

A [more conservative rule](limit/README.md) was fixed before inspection of **405,504 fresh simulated pairs**. On the same new examples the previous maximum native false-alarm rate of 5.58% fell to **3.52%**, with detection of at least 58.72% in each native condition. All 24 native and 24 uniform-grid conditions met both targets. A single 2.30 threshold passed too. The 95% interval for the maximum native rate extends to 7.01%. The 12 material families were already familiar, and the separate reversed-sweep test remains unresolved.

## Using this work

This snapshot contains code, fixed protocols, prediction tables and derived evidence. It excludes the original data, raw solver states, private history and access credentials. Claude Code and OpenAI Codex contributed substantially to design, implementation, analysis and writing. The earlier pilot, the limits of blinding, third-party work and licences are recorded in [NOTICE.md](NOTICE.md).

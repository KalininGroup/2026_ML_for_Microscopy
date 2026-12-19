# TipAUDIT: Automated Detection and Identification of Tip Damage in Atomic Force Microscopy

**ML for Microscopy Hackathon 3** (December 2026)<br>
**Challenge 3.10:** SPM Tip Degradation Detection

Team: Giang Vũ, Minh Phạm, Duy Nguyễn

**Code:** [github.com/uegn/TipAUDIT](https://github.com/uegn/TipAUDIT) ·
**Blind-test predictions:** [predictions.csv](../predictions.csv) ·
**Blind-test replay:** [uegn.github.io/TipAUDIT](https://uegn.github.io/TipAUDIT/)

## 1. Problem

An AFM image is built one line at a time, so a tip change part-way through a 7–17 minute scan
distorts every later line. **TipAUDIT** (**Tip** **AU**to **D**etection and **I**dentifying
**T**ool) decides after each line, from the lines seen so far, whether the tip has changed. The
score is the delay in lines from the true onset to the alarm; early alarms count as misses, and
at most 5% of clean scans may alarm. Secondary tasks are damage type, tip radius and surface.

The organizers released 200 simulated scans (150 training, 50 validation) and held out 50 for a
blind test: beads, pores, gratings, fibers, bacteria and DNA at 1 or 5 nm/px. Damage types are
**gradual blunting**, **abrupt fracture**, **double tip** and **debris pickup**, and damage
shows only where a line crosses a feature.

## 2. Approach

A physics-based spike check and two small CNNs run in four phases. Phases 1–2 decide when the
alarm fires using only the lines seen so far; phases 3–4 add information afterwards and never
revise the alarm line.

| Phase | When it runs | What it does |
| --- | --- | --- |
| 1 · Baseline | First 10% of lines (the tip never changes here) | Subtracts this sample's excess TipNet score from later lines, preventing false alarms on samples that look blunt. |
| 2 · Alarm | Every new line; ~2 ms on one CPU core (a line takes 0.4–1 s) | **Spike check** (no training): a one-line upward jump far above noise and every earlier jump, since a larger tip can only add height. **TipNet** (59k-parameter causal CNN over the newest 33 lines): three lines in a row above threshold. Either check fires and the alarm latches; thresholds are set on the 150 training scans for ≤5% clean false alarms. |
| 3 · Classify | 96 lines after the alarm | **EventNet** (266k parameters) compares 224 lines before and after the change and names the damage type. |
| 4 · Tip and surface | After the last line | Fits a curve to TipNet's per-line radii, models the tip as a 15° cone and erodes the image with it (Villarrubia). |

Both networks were trained only on 4,500 self-simulated strips; no public scan was used for
training.

## 3. Results

### 3.1 Public validation set (50 scans: 40 damaged, 10 clean)

Scans were streamed line by line through the organizers' scoring harness, with all thresholds
fixed from the training scans.

| Metric | Organizers' baseline | TipAUDIT |
| --- | ---: | ---: |
| Damaged scans caught (of 40) | 16 | **33** |
| Median / mean delay, lines | 184 / 283.2 | **2.5 / 112.7** |
| Caught on the onset line or the next (of 40) | 0 | **20** |
| Clean scans with a false alarm (of 10) | 1 | 1 |
| Damage-type macro-F1 | 0.25 | **0.78** |
| Tip radius RMSE, nm (blunting, fracture) | 11.4 | 11.6 |

![Validation: TipAUDIT detects 20 of 40 damaged scans within one line and detects 9 blunting, 9 fracture, 7 double-tip and 8 debris events in total.](../results/figures/summary_validation.png)

*Figure 1. Validation results. Left: damaged scans caught within N lines of the onset. Right:
scans caught per damage type.*

### 3.2 Blind test (50 hidden scans)

The frozen detector, with thresholds fixed in the submission script, was run on the organizers'
50 blinded scans. Every alarm line and predicted type is in
[predictions.csv](../predictions.csv), and each scan can be replayed line by line at
[uegn.github.io/TipAUDIT](https://uegn.github.io/TipAUDIT/). The true labels are held by the
organizers, so these are predictions, not scores.

| Predicted | Clean | Blunting | Fracture | Double tip | Debris | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scans | 10 | 12 | 9 | 8 | 11 | 50 |
| Alarm raised by spike / TipNet | – | 2 / 10 | 7 / 2 | 5 / 3 | 8 / 3 | 22 / 18 |

The detector alarmed on 40 scans (at lines 119–942) and left 10 silent. The pattern matches
validation: TipNet raised 10 of the 12 blunting alarms, where there is no line-to-line jump,
while the spike check raised most fracture, double-tip and debris alarms.

## 4. Limitations and next steps

- **Gradual blunting is the main weakness.** It is caught in 9 of 10 validation scans, but with
  a median delay of 88 lines against 1–2.5 for abrupt damage. The image drifts without a jump,
  so the spike check stays silent, and in most scans the change passes the 0.3 nm visibility
  limit only 14–70 lines after onset.
- **Faint changes:** thin fibers and DNA at 5 nm/px change by only 1.9–2.7 nm, and three double
  tips stay near the visibility limit. Overall, 6 of 40 damaged validation scans were missed and
  1 alarmed early.
- **Reconstruction beyond detection:** we also attempted to recover the true surface by eroding
  each image with the fitted damaged tip. This works reliably only for very simple cases, such
  as the grating `scan_val_029`, where a trench imaged at 28 nm is restored to 56 nm (54 nm with
  the sharp tip); tip-radius estimates only match the baseline.
- **At the limit:** false alarms are 2 of 40 public clean scans (5%), and validation was used to
  compare design variants.
- **Next:** accumulate weak evidence for slow damage, train on more thin-fiber and smooth
  scenes, and confirm slow alarms with a 90° rescan.
- **Reproducible:** a causality test fails if any output depends on future lines; seeds and
  environment are pinned; [scripts/reproduce.ps1](../scripts/reproduce.ps1) regenerates every
  number (~25 min).

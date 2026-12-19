# Tracking defects and their in-gap states in MoS₂ with conductive AFM

**Microscopy Hackathon 3, Challenge 1.24** (Defect-Induced Electronic States in MoS₂ Using Conductive AFM, UC Merced) · Sakibul Islam Sazzad

![Drift-corrected defect maps and drift](figures/f1_tracking_drift.png)

## Result in one paragraph

Without being told where the defects are or at which voltages to look, the workflow corrects drift (up to **3.9 nm** over a sweep), finds the defects that recur across the 82 scans of each dataset, and extracts each defect's I–V curve against its own row-matched background, with an error bar from 2 scans × trace/retrace per bias. The two strong defects in the 86 nm frames **suppress conduction-band current** by up to **2 nA** at +2 V and vanish into the background through most of the gap. But just below the Fermi level they carry **extra current: an occupied in-gap state**, peaking at **−0.4 V** when the bias is swept down and at **−0.6 V** when it is swept up (defect A: +9.1 pA, t = 10.0 and +11.3 pA, t = 11.1). The single defect of the 10 nm frames shows the same peak and the same 0.2 V shift (t = 8.7 and 18.6). A second, weaker class of defects **enhances** conduction and has no in-gap peak. Every bias where a defect cannot be told apart from its surroundings, or where its position had to be interpolated, is flagged.

**Video (1:15):** [video/mic3_mos2_cafm_defects_video.mp4](video/mic3_mos2_cafm_defects_video.mp4) · narration in [video/narration_script.md](video/narration_script.md)

![The in-gap state and its sweep-direction shift](figures/f3_in_gap_state.png)

## Defects found (no prior locations given)

| Dataset (sweep) | Defect | Position (nm) | Seen in frames | Type | Contrast at +2 V | In-gap state |
|---|---|---|---|---|---:|---|
| D1 (+2 → −2 V, 86 nm) | A (#0) | 57.0, 55.9 | 38 / 82 | suppresses | −2043 pA | **−0.4 V**, +9.1 pA, t = 10.0 |
| | B (#1) | 24.3, 28.6 | 35 | suppresses | −1331 pA | −0.2 V, +1.7 pA, t = 4.3 |
| | #2, #3 | 64.8, 59.6 / 48.7, 56.6 | 22 / 19 | enhances | +367 / +300 pA | none |
| | #4 | 64.0, 71.3 | 16 | suppresses (weak) | −306 pA | none |
| D2 (−2 → +2 V, 86 nm) | A (#0) | 52.9, 49.7 | 38 | suppresses | −1694 pA | **−0.6 V**, +11.3 pA, t = 11.1 |
| | B (#1) | 20.6, 22.6 | 35 | suppresses | −850 pA | −0.6 V, +4.3 pA, t = 4.4 |
| | #2 | 44.1, 51.3 | 15 | enhances | +239 pA | none |
| D3 (+2 → −2 V, 10 nm) | #0 | 5.1, 3.5 | 29 | suppresses | −277 pA | **−0.4 V**, +1.5 pA, t = 8.7 |
| | #1 (edge, suspect) | 0.5, 3.4 | 25 | enhances | +346 pA | — |
| D4 (−2 → +2 V, 10 nm) | #0 | 2.6, 0.6 | 17 | suppresses | −284 pA | **−0.6 V**, +3.5 pA, t = 18.6 |
| | #1 | 5.3, 8.0 | 20 | suppresses (weak) | −90 pA | none |

D1 and D2 image the same two defects: A and B move by the same rigid offset between the datasets ((−4.1, −6.2) and (−3.7, −6.0) nm), which confirms the identification. t is the defect-minus-background contrast divided by its standard error (repeats, floored by pixel noise). The D3 #1 candidate sits within 0.5 nm of the frame edge and is reported as suspect.

![I–V curves with flagged biases](figures/f2_iv_curves.png)

## Physical reading

* **Background:** n-type MoS₂. Current rises above **+0.6 V** (86 nm frames) or **+0.8–0.9 V** (10 nm frames, smaller tip–sample area): electrons tunnel into the conduction band. At negative bias only tens of pA flow, on top of a −20 pA amplifier offset.
* **Suppressing defects (A, B, the 10 nm defect):** less conduction-band current, consistent with a locally raised conduction band or a repulsive (negatively charged) centre. Their extra current at −0.4/−0.6 V, where the pristine surface is still insulating, means an **occupied defect level in the gap**, about 0.4–0.6 eV below the Fermi level.
* **Sweep-direction shift:** the in-gap peak moves 0.2 V lower when sweeping up in both pairs of datasets. A defect level whose charge state depends on the bias history (tip-induced charging, or slow trap occupation) would do this; the data show the shift is reproducible, but not its mechanism.
* **Enhancing defects:** more conduction-band current and no in-gap peak: a different defect species (for example a donor-like site).

## Method

1. **Signed contrast maps.** Each current scan is line-levelled (rows are scan lines), its local background is removed, and the result is expressed in noise units. Blobs of either sign are detected, so a defect stays visible through contrast inversion.
2. **Drift from defects, not topography.** The topography of the flake is featureless after levelling (correlation 0.17), so frames are registered by matching their blobs to the defects of the strongest frame. Shifts that disagree with their neighbours in time are rejected; frames with no visible defect (inside the gap) get interpolated positions and are flagged.
3. **Defects without prior knowledge.** A defect is a blob position that recurs in at least 15 of 82 aligned frames and is significant (|t| ≥ 3) at 8 or more biases. Clusters split by drift are merged.
4. **I–V with error bars.** For each defect and bias: mean current in a disk, median current in a ring around it, and a row-matched contrast (each row of the disk minus the same row of the ring) that cancels line-to-line current jumps. The two scans and the trace/retrace give four repeats per bias.
5. **Flags.** "Indistinguishable" where |t| < 3; "position interpolated" where the defect was not seen in either scan at that bias; "near edge" within 1 nm (10 nm frames) or 3 nm (86 nm frames) of the frame border.

## Reproduce

```bash
pip install -r requirements.txt
# unzip the Box folder "ML-SPM Hackathon 3 Sets" here, then
python s00_convert.py      # .ibw -> data/Dataset_N.npz (current trace/retrace, height, metadata)
python run_all.py          # drift, defects, I-V, physics, figures (~20 s on a laptop)
```

Outputs: `results/iv_N.json` (per-defect, per-bias currents, contrast, t, flags), `results/physics.json` (classes, in-gap states, band onsets), `results/drift_summary.json`, and the figures. `mos2_cafm_defects.ipynb` shows them all.

## Limits

* Two scans per bias give four repeats; error bars are floored by the pixel noise but are still small-sample estimates.
* Interpolated positions inside the gap assume smooth drift; a sudden jump there would go unnoticed.
* The absolute current at negative bias includes a −20 pA amplifier offset; contrasts are offset-free.
* The defect species are not identified; the classes come from the measured current response only.

## Data and credits

Data: Kevin Sutherland and co-workers, UC Merced ([challenge repo](https://github.com/joshers1998/MicroscopyHackathonProblem2026_UCMerced)); raw files are not redistributed here. Code: MIT.

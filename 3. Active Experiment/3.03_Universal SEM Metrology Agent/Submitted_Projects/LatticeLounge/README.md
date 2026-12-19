# LatticeLounge: Virtual SEM metrology agent

Team LatticeLounge, Universal SEM Metrology hackathon. **14,494.1 points, 2nd of 10 teams, 15 of 16 tasks solved**
(best attempt per task across the team).

- `sem_agent_v10_hosted.ipynb`: **the final notebook**, the complete agent for all 16 tasks with its code inside.
  Open it in Colab or Jupyter with the secret `SEM_KEY`, run sections 0 and 1, then section 2 (sandbox dry run),
  3 (scored run: rehearses, then asks you to type the task number) or 4 (submit or give up a held run).
- `sem_agent_v9_hosted.ipynb`: the previous notebook
- [What changed from v9 to v10](docs/v10_changes.md), with pictures

## How every run works

1. **Align the column.** Runs start misaligned: source tilt and shift, aperture and stigmator centre are restored.
2. **Find the target.** Code ranks candidates on SE and BSE survey frames; Claude (optional) picks and confirms.
3. **Zoom in**, refocusing and correcting astigmatism at each level, until the feature spans enough pixels.
4. **Measure and check.** Submit at once if the checks pass (the score falls as exp(−t/500)); else hold for a person.

Electrode width and height use **finer acquisition** (4x zoom frames, a tilt series) plus an independent
cross-check; the other 14 tasks use **standard acquisition**.

## Approach per task (team best in italics)

<img src="docs/specimens.png" alt="The four specimens: MEMS comb drive, photonic chip, metalens, ASIC" width="100%">

### MEMS comb drive

- **1. Electrode width: zoom in 4x on the edges.** Two 4x BSE frames put 6 samples inside the 86 nm tolerance
  instead of 1. Edges at the 50 % level, offset calibrated on known chips (28 of 28 exact). *976.3*
- **5. Electrode pitch: skip the fixed finger.** Moving finger centre to the next moving finger centre, measured in an
  SE and a BSE frame that must agree. *990.0*
- **9. Electrode gap: sort the gaps.** The gaps beside a moving finger alternate narrow and wide; the median of the
  narrow set is reported, measured on fresh area. *989.5*
- **13. Electrode height: tilt the stage.** A normal and three tilted 4x views show the side wall, whose apparent
  width grows as w cos t + h sin t; a wall-base correction from known chips refines h. *Still open*

### Photonic chip

- **2. Grating pitch: fit a line through the teeth.** SE at 1.75 kV with 8 periods in view; the pitch is the slope of
  tooth centre against tooth number, with all spacings within 5 %. *926.4*
- **11. Grating duty cycle: tooth width over pitch.** The median tooth width divided by the fitted pitch. *993.1*
- **7. Spiral spacing: look through the heater.** BSE at 10 kV for the buried waveguide, halfway out where the turns
  are nearly straight; the median of small tiles if one crop is not regular. *912.3*
- **15. Cladding heights: tilt the stage.** The tilt fit gives the height of every ridge; the oxide wall to nitride
  block ratio is checked against the frames before it goes in. *965.9*

### Metalens

- **8. Lens diameter: fit a circle to the rim.** The whole lens fills 60 % of the field; rim residual under 0.5 %.
  *955.7*
- **4. Lattice period: read along the fast scan.** In the test field beside the lens, the period along x, since drift
  squeezes the slow axis by a few %. *979.4*
- **12. Pillar diameter: correct for drift.** Area-equivalent diameter divided by the root of the y/x stretch; the
  pillars must agree within 8 %. *992.6*

### ASIC

- **3. Bond pad side: see the metal in BSE.** BSE shows the metal under the passivation too. Edges come from
  projections on both axes, and the two sides must agree within 2 %. *896.9*
- **6, 10, 14, 16. Track widths M4, M3, M2, M1: tell the bands apart by track direction.** BSE at 3.9 kV; the four
  bands look alike, but M1 and M3 tracks run across and M2 and M4 along. The k-th band from the left is zoomed and
  measured. *992.8, 983.0, 965.0, 975.2*

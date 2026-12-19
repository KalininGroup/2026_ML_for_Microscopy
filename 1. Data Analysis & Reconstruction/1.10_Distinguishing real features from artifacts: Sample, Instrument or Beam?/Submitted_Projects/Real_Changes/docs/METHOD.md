# Method

## Overview

![One recording, from frames to answer](figures/one_recording.svg)

![Tuning and answering](figures/tuning_and_answering.svg)

**The idea.** When the image changes, a microscopist first asks whether a known imaging change, such as a shift or a
blur, explains it. We do the same for every pair of frames, and then look at what is left. What is left shows the
cause.

The first chart follows one recording; sections 1–4 below take its boxes in turn. The second chart shows the only
learned part: the thresholds of the rules, tuned by 5-fold cross-validation (5×CV). This hybrid is deliberate. The
measurements and rules come from the physics of each fault, so every answer traces back to one measured value and one
threshold, and a new failure mode is one more rule.

## 1. Turn each frame into each other frame with named transformations, then compare

**Prepare.** Each frame is moved back by the logged stage position. The finest detail (above 0.36 cycles per pixel,
where sub-pixel shifts are unreliable) is filtered out.

**Transform.** For each of the 10 pairs of frames $(i, j)$, we change frame $i$ to look as much as possible like
frame $j$. The change is **one transformation built from named parts**:

![The named parts: blur, astigmatism (an elongated, tilted blur), smear and contrast, each as a kernel and its effect on a frame](../reports/reproduced/transformations.png)

The picture above shows each named part as a kernel and its effect on a frame. In formulas: first a small shift, then
one kernel $K$, a linear combination of the named shapes:

$$F_i' = F_i \text{ shifted by } (dx, dy), \qquad T(F_i) = c + K * F_i', \qquad K = a_{\mathrm{id}}\, \delta + a_{\mathrm{blur}}\, G_r + a_{\mathrm{astig}}\, G_{\theta, w, l} + a_{\mathrm{smear}}\, L_{\ell, \phi}$$

($\delta$: the unchanged frame. Every part acts on the same shifted frame $F_i'$; the unshifted frame is not used.)

| Part | Shape parameters (searched) | Undoes |
| --- | --- | --- |
| $F_i'$: shift | $dx, dy$ (at most 1 px plus five times the readout error of the stage log) | the specimen sits slightly elsewhere than the log says |
| $G_r$: round blur | radius $r$ | a focus change (a negative strength sharpens) |
| $G_{\theta,w,l}$: astigmatism | angle $\theta$, width $w$, length $l$ | blur stronger in one direction |
| $L_{\ell,\phi}$: smear | length $\ell$, angle $\phi$ | the stage moved during the exposure |
| strengths $a$, offset $c$ | solved by least squares | contrast (the sum of the strengths) and brightness |

![Frame 1 of a real sample, the same frame after the one transformation fitted onto frame 5, and frame 5: similarity 0.92](../reports/video/readme/scene_05_measure.png)

**Fit.** For given shape parameters, least squares gives the strengths and the offset (with a small penalty, so that
they do not amplify noise). A bounded search over the eight shape parameters, started from a coarse grid, repeats
this fit. We fit both directions, $i \to j$ and $j \to i$, and average them.

**Why it works.** A transformation acts on the whole frame in the same way. It can undo an imaging change, but it
cannot recreate a part of the specimen that changed. So what is left measures real change.

**Measure what is left.** For each pair, the similarity is

$$s_{ij} = 1 - \frac{\mathrm{Var}\big(T(F_i) - F_j\big) - \big(\sigma_{T}^2 + \sigma_j^2\big)}{S_j}, \qquad \text{clipped to } [0, 1],$$

where $\sigma_j^2$ is the pixel noise (one value per recording, known from the electron counts),
$\sigma_T^2 = \sigma_i^2 \sum K^2$ the noise the transformation carries over, and $S_j$ the signal variance of frame $j$.
$s_{ij} = 1$ means the frames differ only by noise. The step and beam rules read these 10 similarities; the
detector, drift and fringe rules use their own measurements (step 3).

## 2. Read the pattern of the 10 similarities

![Similarity of every pair of frames: all similar for a real sample, two blocks for an instrument step, fading with time for beam damage](../reports/video/readme/scene_06_patterns.png)

Each grid shows the similarity of frame *i* (row) with frame *j* (column). For an instrument step, the two blocks
meet at the frame where the fault first occurred.

## 3. Four checks for faults the similarity hides

The similarity misses two faults: the fitted shift absorbs drift, and one bad column barely changes it. In crystals,
the lattice also gives a sharper test than the whole image. The picture shows what each check looks for; here is how:

![Detector defect, hidden drift and a focus jump in a crystal](../reports/video/readme/scene_07_extras.png)

- **Unlogged drift:** each frame is cross-correlated with frame 1 to find how far the image really moved. If an
  extra constant speed (up to 7 px per frame) explains the movement clearly better than the stage log, within the
  log's readout error, the image drifted. (Not used for crystals, where fringe position is the sharper test.)
- **Detector defect:** a bad pixel or column stays at the same place on the detector while the specimen moves with
  the stage. Each frame is predicted from the other frames (moved by the stage log); a pixel or column that stays off
  by more than about 25 robust standard deviations from some frame on is a defect, and that frame is its start.
- **Fringe strength** (gold, silicon, SrTiO₃): a focus step can make one set of lattice fringes suddenly weaker.
  The strength of up to 14 fringes is measured in every frame. A smear during the exposure also weakens fringes,
  those running across it; its direction is not known, so 12 directions (every 15°) are tried and the one that
  explains the changes best is kept. If "the same fringes, each frame smeared" still fits clearly worse than "two
  groups", it is a focus or astigmatism step.
- **Fringe position** (crystals and graphene): the lattice pins the image position to a fraction of a pixel. If
  frames sit further from where the stage log puts them than its readout error allows, the image drifted.

## 4. Decide: rules checked in order

Each rule turns one measurement into a ratio

$$r = \frac{\text{measured value}}{\text{threshold}} .$$

Six rules are asked in order. The first with $r \ge 1$ decides; if none, the answer is "sample". Some rules combine
two measurements: drift, step and fringe strength use the smaller of two ratios, and the defect rule uses the larger
of a pixel score and a column score.

![The rules checked in order, a tuning curve and the not-sure band](../reports/video/readme/scene_08_rules.png)

The picture shows the six rules in their order. What it leaves out:

- **Step** compares the pairs across one frame with the pairs on either side.
- **Beam** looks for $1 - s_{ij}$ building up with the time between frames, steadily or levelling off. If that is
  unclear, it compares the dose received with what the specimen tolerates (frozen protein 12, UiO-66 2
  electrons/Å²). Gold, silicon and SrTiO₃ are never called beam damage.
- **Fringe** checks run only where there is a lattice.

**"Not sure"** in three cases: any rule asked has $1/1.3 < r < 1.3$ (close to its threshold); a "sample" answer
comes with frames that already differ a lot; or graphene is called "sample" (a weak focus change can hide in its
noise).

**Tuning** (second chart in the overview). The 12 thresholds start at hand-set values; three or four moved per model, in three rules
(step, fringe strength, beam). The not-sure band (1.3) and the two other not-sure conditions are hand-set. A vote of
the five models is "sure" when the models that agree add up to at least 3.5, a sure model counting 1 and a not-sure
one ½, and there is no tie.

Back to the [README](../README.md).

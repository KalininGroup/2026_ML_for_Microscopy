# 2.2 Graphene interaction model: pixel scale and Si matching (17 Dec 2026)

**Status: done for the three listed tests.**

* Done: tests 1 (pixel scale), 2 (Si matching across radii) and 3 (motion vs persistence on identical links).
* Result: the frame-to-frame motion **can't** identify a force law (section 3). The one physical measurement that survives is the static Si–C bond (section 4).
* No force law is claimed.

This covers the board decision ("reconcile the nominal pixel scale with observed carbon pair distances") and next
test 2 (lost and unmatched Si sites across matching radii).

**Data:** the challenge's own `3DStack13-1-coord.npy` (50 frames of C/Si coordinates) and `3DStack13-1-exp.npy`
(the 50 raw 512 × 512 frames), from `repo/2. Physics Discovery/2.2 …/data`.

## 1. The nominal scale is wrong by exactly a factor of 2 (`pixel_scale.py`)

The dataset note says "16 nm FOV on 512 px", which gives **0.3125 Å/px**. At that scale the carbon first-neighbour
peak (9.07 px) would be a **2.83 Å bond**, twice graphene's 1.42 Å. Five measurements of the scale, frame by frame:

| method | uses the coordinates? | median scale (Å/px) | vs nominal |
|---|---|---:|---:|
| raw video, graphene {10-10} reflection (d = 2.130 Å) | **no** | 0.1572 | −49.7 % |
| raw video, graphene {11-20} reflection (d = 1.230 Å) | **no** | 0.1553 | −50.3 % |
| 1st C–C neighbour peak (1.42 Å) | yes | 0.1566 | −49.9 % |
| 2nd neighbour shell (2.46 Å) | yes | 0.1574 | −49.6 % |
| 3rd neighbour shell (2.84 Å) | yes | 0.1598 | −48.9 % |

* **The scale is 0.156 ± 0.001 Å/px,** so the field of view is about **8.0 nm**, not 16 nm.
* Two of the five methods (the Fourier reflections of the raw frames) never touch the extracted coordinates, so this
  is not an artefact of the atom finding. They agree with the coordinate methods to about 1 %.
* **The coordinates are atoms on a honeycomb, not hexagon centres:**
  * the median coordination is 3 neighbours within 1.3 × d₁;
  * the shell ratios are d₂/d₁ = 1.720 (√3 = 1.732) and d₃/d₁ = 1.954 (2).
* **Local bonds agree with the long-range lattice to about 1 %.** At the {11-20} scale, the first-neighbour peak is
  1.409 Å (graphene 1.42) and the second shell 2.428 Å (2.46).
  * The {10-10} and {11-20} rings themselves differ by 1.2 %, so this is the calibration limit.
  * Nothing here points to strain or to a localization bias above ~1 %.
* **Scan distortion is small.** The first-neighbour distance varies with direction by 1.2 % (0.6–1.9 % per frame).
* **Late frames degrade:**
  * the carbon count falls from 2,028 (frame 0) to about 1,350 (frames 45–49);
  * the Fourier rings weaken (frames 42–48 read 0.12–0.15 Å/px);
  * the coordinate-based scale stays at 0.150–0.162.
  * The decile medians drift from 0.1552 to 0.1587 (+2 %), consistent with damage-induced lattice changes, or a small
    magnification drift.

**What this means for the task:**
* The baseline (`task22_graphene_ff.py`) already rescales so that the median first-neighbour distance is 1.42 Å.
  That is **circular**: the fitted equilibrium C–C distance equals 1.42 Å by construction.
* With the Fourier calibration, the bond length becomes a **measurement** (1.409 Å, within the ~1 % calibration
  limit).
* Any pixel-based thresholds set while assuming the nominal scale are off by 2×. In particular, the 4 px matching
  radius used in the motion tests is 0.62 Å, not 1.25 Å.

## 2. Lost and unmatched Si sites across matching radii (`si_matching.py`)

Scale 0.1553 Å/px. The table covers Si sites in frame t that have a Si site within radius r in frame t+1, pooled
over all 49 frame pairs. There are 14–29 Si per frame (median 19).

| radius | Si matched | relabelled as C | nothing there (lost) | Si in t+1 with no Si in t |
|---:|---:|---:|---:|---:|
| 0.3 Å (1.9 px) | 11.9 % | 3.5 % | 84.6 % | 88.2 % |
| 0.5 Å (3.2 px) | 26.2 % | 7.7 % | 66.1 % | 74.1 % |
| **0.62 Å (4 px, the review's radius)** | 35.6 % | 12.5 % | 51.8 % | 64.7 % |
| 0.7 Å (4.5 px), half a bond | 39.4 % | 15.6 % | 45.0 % | 60.8 % |
| 1.0 Å (6.4 px) | 52.9 % | 20.9 % | 26.2 % | 47.3 % |
| 1.4 Å (9.0 px), one bond | 64.2 % | 22.3 % | 13.5 % | 35.6 % |
| 2.0 Å (12.9 px) | 72.7 % | 22.0 % | 5.4 % | 26.7 % |


* **Most Si identities don't persist between frames at any radius that stays inside one atomic site** (≤ 0.7 Å, half
  a bond).
  * Even beyond a full bond, 22 % of Si sites become C at the same place, and a quarter of next-frame Si sites have
    no Si predecessor.
  * So the Si labels flicker (labelling noise, or real substitution events). Position jitter alone can't explain it.
* The review's "49/178 silicon sites survived matching" (28 %) at 4 px fits the 35.6 % matched here.
* **Consequence:** a motion or force-law test on Si links mostly measures label and matching noise. A larger radius
  doesn't fix it: beyond ~0.7 Å it starts linking neighbouring sites. Si tracking needs labels that persist (e.g.
  intensity-based Si classification across frames) before any Si–C force law can be tested.

## 3. Motion predictions vs persistence on identical links (`motion_test.py`, `field_test.py`)

**Setup:**
* **Links:** mutual nearest neighbours between consecutive frames within 0.7 Å (half a bond), any species.
* **Same links for all:** every predictor is scored on exactly the same 754–1,116 links per frame pair.
* **Fit and score:** parameters are fitted on frames 0–39 and scored on 40–49. The board metrics are the median
  per-frame error and the pooled Si error.

| predictor of x(t+1) | median per-frame error | pooled Si error (n = 71) |
|---|---:|---:|
| persistence, x(t) | 0.473 Å | **0.433 Å** |
| + global drift of the previous pair | 0.469 Å | 0.454 Å |
| + harmonic spring toward the centroid of the 3 neighbours (k = 0.17, fitted) | 0.469 Å | 0.454 Å |

* **The spring model is a real physical model.** In ideal graphene every atom sits at the centroid of its three
  neighbours, so pulling an atom toward that centroid is a valence-spring restoring force.
* **It adds nothing over drift.** It beats persistence in 5 of 9 test frames and drift in 6 of 9, which is chance
  level. On Si it is worse than persistence.

**Why nothing beats persistence: the motion is a random smooth field, not atoms moving about their sites.**

* **Neighbours move together.** Displacement correlation, with global drift removed:

  | pair distance | correlation |
  |---|---:|
  | 0–2 Å | 0.60 |
  | 2–4 Å | 0.50 |
  | 4–8 Å | 0.35 |
  | 8–16 Å | 0.20 |
  | 16–32 Å | 0.05 |
  | 32–64 Å | ≈ 0 |

  An 8 Å neighbour-average field explains 38 % of the variance in a typical frame (21–68 %). That is a non-rigid
  scan or drift distortion with a correlation length of about 10 Å.
* **It's unpredictable from the previous frame.** Consecutive displacements have a lag-1 correlation of −0.04.
  * Pure localization noise would give −0.5.
  * A restoring force or a persistent drift would give a clearly non-zero value.
* **It's unbounded.** The mean squared displacement grows linearly with lag:

  | lag (frames) | 1 | 2 | 3 | 5 | 10 | 20 |
  |---|---:|---:|---:|---:|---:|---:|
  | MSD (Å²) | 0.14 | 0.22 | 0.30 | 0.48 | 0.91 | 2.0 |

  Atoms vibrating about lattice sites would plateau instead.
* **Conclusion:** the frame-to-frame signal is a random-walk distortion field. One-step prediction can't beat
  persistence, and a force law can't be fitted to it. The fitted k = 0.17 is what you get from regression toward the
  neighbour mean. It doesn't measure a stiffness.
* This explains the long history of near-ties on the board: every "gain" was smaller than this field's frame-to-frame
  variance.

## 4. Static Si–C bond (`sic_bond.py`)

* **Method:** compare each Si's bonded neighbour distance with the median C–C bond within 6 Å in the same frame.
  * The ratio doesn't depend on the pixel calibration.
  * Si–Si pairs and edges are skipped. 610 Si observations over 50 frames qualify.

| Si site | n | Si–C / local C–C | Si–C at C–C = 1.42 Å |
|---|---:|---:|---:|
| 3-fold | 304 | 1.078 | **1.53 Å** |
| 4-fold | 28 | 1.091 | 1.55 Å |
| all bonded (IQR 1.03–1.15) | 610 | 1.087 | — |

* **What it shows:** the projected Si–C bond is about 8 % longer than C–C. That's physically sensible: Si is larger
  than C.
  * The image is a projection, so the measured value is the in-plane component.
  * If the 3D Si–C bond is 1.7–1.8 Å (typical calculated values for substitutional Si in graphene), the Si sits
    roughly 0.7–0.95 Å out of the plane.
  * That is an inference, not a measurement.
* **2-fold sites:** 275 observations are 2-fold. These are Si at edges, next to vacancies, or with a missed neighbour,
  and they're excluded from the 3- and 4-fold rows.
* This is the one interaction-level quantity the data support directly. A pair potential fitted to g(r) would
  reproduce these bond lengths, and nothing more, unless independent dynamics are available.

## Reproduce

```bash
../.venv/bin/python pixel_scale.py    # ~20 s, writes scale.json
../.venv/bin/python si_matching.py    # ~2 s, writes si_matching.json (needs scale.json)
../.venv/bin/python motion_test.py    # ~5 s, motion.json
../.venv/bin/python field_test.py     # ~20 s, field.json
../.venv/bin/python sic_bond.py       # ~5 s, sic_bond.json
```

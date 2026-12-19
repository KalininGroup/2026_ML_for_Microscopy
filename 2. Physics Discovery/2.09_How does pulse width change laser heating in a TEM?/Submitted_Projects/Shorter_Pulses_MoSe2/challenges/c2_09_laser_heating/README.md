# 2.9 Is a shorter laser pulse worth testing on MoSe2?

> **In one sentence:** yes, but together with stronger pulses. **Hypothesis:** bare MoSe2 heats about ten times less (17 K/mW, measured) than textbook values predict most likely because only about a tenth of the quoted laser power reaches the sample (losses in the delivery optics and window; not measured). Direct test: a power meter at the sample plane. With this reading a 300 µs pulse at 9.2 mW reaches 0.72 (0.66-0.79) of the heating of a 10 ms pulse (0.65 with 1/e beam radii); if the film were instead better cooled, 0.84. Published images ask for at most 0.53 to 0.80.

**Measured:** 17 K/mW for bare MoSe2 under continuous light, by the authors of the movies. **Assumed:** why this is ten times less than textbook values give. One fitted number removes the gap, and the absolute temperatures rest on it. The ratio between the pulses depends on the reason for the gap. If less light is absorbed, the whole curve is only scaled, so the ratio is the same with or without the fit: this is how the model is built, not evidence for it.

| | |
|---|---|
| Status | solved as a model; absolute temperatures only as good as one published calibration |
| Data | two published TEM movies, the starter package, one temperature calibration |
| Please check first | how much laser power really reaches the sample, and how fast does it cool after a pulse? |

## The problem
A laser inside an electron microscope heats an amorphous tungsten selenide film (WSex) until it crystallises on graphene or on MoSe2. The movies use 10 ms pulses. Is the film already at its final temperature after 300 µs? If not, a shorter pulse changes time and temperature together.

## What we did
1. **Heat model** (`heat.py`). The film hangs over a 2.5 µm hole and rests on a perforated nitride membrane (200 nm thick, 0.5 mm window, cold frame). Film and nitride exchange heat.
2. **Baseline:** one temperature for the heated spot.
3. **Calibration.** One scale makes the model give the published 17 K/mW for bare MoSe2 under continuous light, read in two ways: less power absorbed, or better cooling. "Better cooling" makes *every* path of heat about ten times more conducting; this is a scaling, not a mechanism we found. We judge the first more likely: membrane and grid should not carry heat away better than bulk values say, while power can be lost before the sample (delivery optics, window). This is a hypothesis, not a measurement; we lead with that reading and keep the other as the alternative. The results below give each reading separately.
4. **Uncertainty:** 1000 random draws of all material values.

## Results
Rise at the centre at the end of one 9.2 mW pulse: median (5 to 95 %); add 25 for °C; each reading of the calibration separately. The beam radii (3.7 and 5.2 µm) are published as 1/e² radii, but 1/e fits the authors' own calculation better. We saw this only after the fit, so we give both and keep the published radii, and 0.72, as the headline: the outside test concerns a metal film, not our film on nitride, and choosing the radii after seeing it would be tuning. With 1/e radii every ratio is lower.

| Case (radii 1/e² unless stated) | Less power absorbed (likely) | Better cooling | Baseline |
|---|---|---|---|
| Graphene, 10 ms | 81 K (48-130) | 89 K (53-141) | 190 K |
| MoSe2, 10 ms | 196 K (128-280) | 211 K (138-302) | 255 K |
| MoSe2, 300 µs | 141 K (90-206) | 177 K (119-247) | 255 K |
| **300 µs / 10 ms** | **0.72 (0.66-0.79)** | 0.84 (0.77-0.89) | 0.98 / 1.00 |
| 300 µs / 10 ms, radii 1/e | 0.65 (0.59-0.71) | 0.78 (0.72-0.84) | |

**Warning: the graphene row is probably too cold.** The model gives 106 °C (73-155) with less power absorbed, yet at 9.2 mW the film in the movie is already crystalline. The authors saw crystals at 160 °C when they heated such a film slowly on a chip. So the calibration, measured on MoSe2, may not hold for graphene, or the range is too narrow. The advice below concerns MoSe2 only and uses the ratio, not this temperature.

**Two cases outside the range.** If only the nitride conducts better (30 times, with the best values for the film), the ratio is 0.98. If the beam is wider than published, it is 0.54 (radius 10 µm) or 0.39 (20 µm). We do not claim that either is real.

![Heating curves and loss of heating against pulse width](heating.png)
*Radii 1/e². Right: share of the 10 ms heating that a shorter pulse reaches; black bar: upper limits from published images; dotted: the baseline.*

The spot alone settles in 8 µs if it is better cooled, in 75 µs if less power is absorbed; the baseline ratio stays at 1.00 or 0.98. The nitride around it keeps warming for milliseconds. The temperature ranges overlap, yet the short pulse is the cooler one in every draw.

![Labelled regions and change of the film with power](movies.png)
*Boxes, 9.2 mW: layers on edge on graphene (0.71 nm apart), crystal planes on MoSe2 (0.25 nm). Right: the amorphous grain disappears, on MoSe2 between 6.7 and 8 mW. Frames: Liu et al. 2021, CC BY-NC 4.0, boxes and plots added.*

## Recommendation
On fresh MoSe2 areas, with 10 ms pulses at 9.2 mW (five, 50 ms in all) as control:
1. **Equal number of pulses:** five 300 µs pulses at each of **9.2, 12, 15 and 18-20 mW**.
2. **Equal total time:** about 167 pulses of 300 µs at 13 mW, also 50 ms in all; under 6 minutes at 0.5 Hz.

*Why these powers.* With less power absorbed, 300 µs at 9.2 mW should act like 10 ms at 6.0 to 7.3 mW (5.4 to 6.6 with 1/e radii), where the film only starts to change. Matching the 10 ms temperature needs 12.8 mW (11.7 to 14.0; 14.2, 12.9 to 15.6, with 1/e radii): 12 and 15 mW bracket it, 13 mW is the single best guess for the long series. The published images (ratio at most 0.53 to 0.80) ask for at least 11.4 to 17.3 mW: hence 18-20 mW.

*How to read it.* If one of the stronger short pulses gives the 10 ms structure, temperature decides. If five pulses fail but 167 succeed, total time matters too. If both fail, 13 mW was too cold or the length of the single pulse matters: repeat the long series at 18-20 mW.

**What the authors already did with 300 µs.** Their thesis (p. 56) used 300 µs pulses on MoSe2 at 22 to 29 mW, up to 40 in a row, and found the same general trends as with 10 ms; another series starts at 13 mW.
New here are the powers below 13 mW and the comparison at equal temperature and at equal total time.

**Measurement that could change this:** the temperature at the end of a 300 µs pulse relative to 10 ms, for example from the exciton shift. At 0.9 or more, the same-power shot alone is enough; at 0.6 or less, start at 15 mW and go to 20.

**Centre to edge (stretch goal).** After 300 µs the centre is 42 K (20-80) hotter than the hole edge. It is the same after 10 ms, so the advice stands.

**How to tell the two reasons apart (`reasons.py`).** Follow how the film cools after a 10 ms pulse. No absolute temperature or laser power is needed, only the signal relative to its value at the end of the pulse, for example the exciton shift:

| After a 10 ms pulse, in our model | Less power absorbed | Better cooled |
|---|---|---|
| time to fall to a tenth of the rise | 3.8 ms (2.3-5.4) | 0.7 ms (0.4-1.4) |
| rise left after 1 ms | 19 % (14-24) | 8 % (4-13) |
| 300 µs / 10 ms | 0.72 (0.66-0.79) | 0.84 (0.77-0.89) |

The first line separates the two best: the ranges do not overlap. It needs a probe faster than a millisecond. A power meter at the sample position, or the heating of a film of known absorption, would test the first reason directly.

## Why we believe it
- **Zero power:** rise 0 K. **Exact solutions:** within 0.4 %.
- **Published calculation, same laser system** ([Wu 2018](https://doi.org/10.1017/S1431927618015465), metal film): 516, 880 and 1434 °C against 520, 890 and 1445 with 1/e radii; 15 % too hot with 1/e². Two points fit less well: after 20 µs we give 1362 against 1310 °C, and 8 µm off centre 810-868 against 940 °C. This tests the beam and the heat equation for one plain sheet, not our model of film and nitride.
- **Continuous light:** 17 K/mW is met by construction; we read 16 (14-18) from the published shift.
- **Published damage, the only outside test of the ratio.** A series of 300 µs pulses at 28 mW leaves a crystalline film ([Liu 2021](https://doi.org/10.1021/acsnano.1c00571), Figure S4), while 10 ms pulses start to open holes at 14.9 mW and strip large patches at 16.7 mW ([thesis](https://trace.tennessee.edu/utk_graddiss/6694), Figure 3.10). Loss depends on time as well as temperature. Corrected for total time (10 to 20 short pulses, 3 to 6 ms, against 50 ms; activation energy at least 1 eV, our assumption), the ratio must be below **0.53 to 0.80**. This contradicts the baseline and the upper part of our range, and fits "less power absorbed" best.
  It is a weak test: the single 28 mW pulse of the same figure allows up to 1.05, a lower activation energy or another alignment would relax the limit, and the caption says "300 ms" where the drawing says 300 µs. We follow the drawing; if the caption were right, the argument would fall.
- **Against us:** the thesis says its simulations "just" reach a steady state in 300 µs, yet speaks of "reduced temperature". Its geometry is not given.

## Limits and open doubts
1. **The factor of ten.** Literature values give 161 K/mW (109-242), 17 was measured. One test per candidate (`missing_heat.py`, mid-range values, start 156):

| Candidate | Result |
|---|---|
| MoSe2 is a 30 µm crystal, not a full sheet; interference in the nitride | 160 and 171 K/mW: no |
| MoSe2 only over the hole | 61 K/mW: part at most (rises 366 and 279 K, ratio 0.76) |
| Beam radii 1/e; beam off target | 129 K/mW: small part; needs 139 µm |
| Weak absorption at 77 K | no: at 13 mW the crystal is at room temperature, where 5-7 % is known |
| Better heat sink | not alone: the drop inside the hole is already 28 K/mW (12 at best) |
| Less power on the sample (losses in the delivery optics and window) | our hypothesis for the more likely reason; test: a power meter at the sample plane. Against it, at a tenth of the power Wu's metal film would stay near 107 °C, and it broke up; that thin metal film has a very different specific heat from the film of this task, so this is not decisive |

2. **Graphene looks too cold** (warning under the results table). Crystals appear near 7 mW on both substrates, where we get 90 °C on graphene and 180 °C on MoSe2. The thesis says most heat goes into the nitride, the paper that it absorbs 0.02 %: measure a bare grid.
3. **Our assumptions, not measured:** ±3 K/mW on the calibration, ±10 % on the beam, ±30 % on WSex absorption, its conductivity (0.2-2 W/m/K) and thickness (1-3 layers), absorption of hot MoSe2 (0.6-1 of the cold value) and of film on nitride (0.6-1.1), nitride conductivity at 77 K (0.6-1; the cold mount of the 17 K/mW measurement, while our pulses start from 25 °C), upper limits of heat capacity and contact conductance.
4. **Simplified:** constant properties, no heating by the electron beam. The 0.25 nm planes may belong to MoSe2 or WSe2 (0.28 nm expected; the 40° tilt could explain it).

## How to run it
Python 3.10, NumPy, SciPy, Matplotlib, OpenCV. A few minutes; `run.py`, `missing_heat.py` and `reasons.py` were run again from a clean copy with the same results; `movies.py` earlier, with the movies already downloaded.
```bash
python run.py              # all numbers, in results/; change the pulse with --power 12 --pulse-us 300
python missing_heat.py     # table of candidates, and the two cases outside the range
python reasons.py          # less absorbed or better cooled: ratio, cooling, time constants
python figure.py
python movies.py FOLDER    # FOLDER holds movie-frame-pulse-map.csv of the starter package; downloads 48 MB
```
## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Challenge and starter package: Ben Wolf, Waviks (no licence stated; not copied).
- Liu et al. 2021: movies and supporting information, CC BY-NC 4.0, also for `movies.png`. **The main article is behind a login and was not read.**
- Partly read: MoSe2 [Zhang 2015](https://arxiv.org/abs/1509.07100), [Saleta Reig 2021](https://arxiv.org/abs/2109.09225), [Ugeda 2014](https://arxiv.org/abs/1404.2331); nitride [Ftouni 2015](https://arxiv.org/abs/1506.01838), [Zhang 2021](https://arxiv.org/abs/2002.09017); graphene [Lee 2011](https://arxiv.org/abs/1103.3337).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).

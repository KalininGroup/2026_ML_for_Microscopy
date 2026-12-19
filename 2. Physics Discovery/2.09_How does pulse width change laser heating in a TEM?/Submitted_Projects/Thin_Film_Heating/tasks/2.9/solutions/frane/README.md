# 2.9 Laser heating: is a 300 us pulse worth testing on MoSe2? (F1, 16 Dec)

Run: `python heat.py --starter <unzipped organiser starter> --out out --power 9.2 --widths 10 0.3` (numpy, scipy, matplotlib; about 1 min). Results: `results.json`, `curves.png`.

**Model.** Radial heat flow: film over the 2.5 um hole, film on perforated 200 nm SiNx outside it, silicon frame at 298 K. This supplies the heat capacity the starter does not give.
Two time scales follow: the film over the hole reacts within microseconds, the SiNx window needs milliseconds.

| case, 9.2 mW | end-of-pulse temperature, median (5-95 %) |
|---|---|
| S1 graphene, 10 ms | 408 K (363-482) |
| S2 MoSe2, 10 ms | 605 K (499-794) |
| S2 MoSe2, 300 us | 536 K (456-707) |

- The two MoSe2 ranges overlap because both share the same unknowns. Compared draw by draw, the short pulse is cooler (it must be, in a passive linear model): by 62 K (41-110), i.e. 79 % (71-87 %) of the long-pulse rise.
- **Recommendation: worth testing, but as a test of time at temperature, not as a way to cool the film.** 300 us cuts the heated time about 33 times and the rise only about a fifth. Add a control: 10 ms at about 79 % power (same predicted peak).
- **Measurement that could change this:** film temperature (EELS exciton shift) at the end of a 300 us and a 10 ms pulse on the coated film. A ratio near 1 makes it a pure time test; a ratio far below 0.7 means the membrane stores more heat than modelled.
- Stretch goal: centre-to-edge difference after 300 us is 198 K (101-480). Large: one temperature per hole is a simplification, and the centre is hotter than the table.

**Checks.** Zero power: 0 K rise. Continuous wave: 21 K/mW (15-30) after FITTING to the published 17 K/mW; not a prediction. My own conversion of the digitised exciton energies gives 16.9 K/mW.
Grid 160 against 400 nodes: medians within 4 K; the 95 % limits move by up to 23 K.

**Weak points.** (1) Before fitting, my ranges give 72 K/mW (25-194), four times too high, so the package absorptances, the delivered power or my conductivities are off; the fit hides which.
(2) Conductivities, heat capacities, film thickness and emissivity are ranges I chose (marked PRIOR), not measurements of this sample; 275 effective draws.
(3) The beam a, b are read as radii in 70 % of draws, diameters in 30 %. (4) Linear model: no temperature-dependent properties, no heat of crystallisation.

**Labelled regions, 9.2 mW, frame 78** (`regions.png`, `regions.json`; `python regions.py <movie folder> regions.png`, needs ffmpeg):
- Graphene: three curved dark lines, spacings 0.75 and 0.67 nm (mean 0.71; the organisers' example gives about 0.7). Absent in the same box at 0 mW. Evidence of local layered order. Line placed by eye, one region.
- MoSe2: straight fringes, 0.25 nm. The same box shows 0.25 nm fringes at 0 mW too, so at least part of them comes from the MoSe2 support; they do not prove that the new film crystallised. The patchy contrast at 9.2 mW is new.
- For the follow-up, judge the film with diffraction or a signal that separates WSe2 from MoSe2, not by fringes alone. The movies give no temperatures.
Movies: Liu et al., ACS Nano 15 (2021) 8638, CC BY-NC 4.0 (not in this repository).

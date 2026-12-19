> **Development note, not the submitted result.** The submitted numbers are in `README.md` and `REPORT_2PAGE.pdf`.

# Beam moved toward the SiN edge: heating and cooling at the hole centre and edge

Challenge 2.9 (Waviks) · `hybrid_offset.py` · hybrid model in 2-D, MoSe₂ + precursor at 9.2 mW, nominal inputs

## Short answer

Moving the laser centre from the hole centre to the hole edge changes the cooling very little. The hole average drops by 5 K (548 to 543 K at 10 ms), and cooling rates at each point change by 25 % or less. The beam (5.2 × 3.7 µm) is four times wider than the hole (2.5 µm), so a 1.25 µm shift moves little of the light. The web around the hole is coated, absorbs light and is heated by the same beam, so it does not act as a cold heat sink on these time scales. The real heat sink is the Si frame 250 µm away.

Pulse width is the strong knob for cooling. After a 10 ms pulse the hole needs 6–8 ms to lose 90 % of its rise. After a 300 µs pulse it needs only 0.36–0.56 ms.

## Model

- The off-centre beam breaks the axial symmetry of `hybrid.py`, so the same hybrid physics is solved in 2-D. It uses linear finite elements in scikit-fem (Model C's approach) over the whole 0.5 mm window, with the frame at 298 K.
- Every hole within 12 µm is drawn (square lattice, 4.5 µm pitch). Further out the web is the same smoothed layer as in `hybrid.py`. The mesh is 0.06 µm near the hole (57 121 nodes).
- Hybrid inputs at nominal values: MoSe₂ k = 46 W/m·K, precursor k = 1.2 W/m·K, SiN k = 2.5 W/m·K, absorptances 6 % (MoSe₂), 5 % (precursor), 0.02 % (SiN). The film covers every hole and the web.
- Same calibration as the hybrid. The unscaled 2-D model gives 140.7 K/mW for bare suspended MoSe₂ with a centred beam, so η = 0.121 brings it to 17 K/mW. The axisymmetric hybrid gives 0.131. The hole average at 10 ms is 548 K here, against 543 K in the axisymmetric hybrid.
- Beam: elliptical Gaussian, 1/e² semi-axes 5.2 µm along x and 3.7 µm along y. Its centre moves along +x by 0, 0.6 and 1.25 µm (hole centre, halfway, hole edge).
- Probe points: hole centre, near edge (x = +1.1 µm, beam side), far edge (x = −1.1 µm), and SiN rim (x = +1.45 µm, on the web just outside the hole).

![Beam positions](outputs/fig11_offset_schematic.png)

Fig. 11. Top view to scale. Dark blue: imaged hole. Light blue: neighbouring holes, also covered. Grey: SiN web. Red: beam centre and its 1/e² ellipse (dashed). Black markers: probe points.

## Temperature at the end of the pulse (9.2 mW)

| Point | 10 ms, beam centred | 10 ms, beam at edge | 300 µs, beam centred | 300 µs, beam at edge |
|---|---|---|---|---|
| Hole centre | 573 K | 565 K | 472 K | 464 K |
| Near edge (beam side) | 535 K | 542 K | 434 K | 441 K |
| Far edge | 535 K | 522 K | 434 K | 421 K |
| SiN rim (beam side) | 526 K | 534 K | 425 K | 433 K |
| Hole average | 548 K | 543 K | 447 K | 442 K |

- The hole centre stays the hottest point at the end of the pulse, even with the beam at the edge. The suspended film conducts heat poorly compared with the web, so the centre of the hole keeps the heat.
- With the beam at the edge, the two edges differ by 20 K. The beam side is warmer, and the far side is cooler.
- 300 µs is 100 K cooler than 10 ms at every point, for both beam positions.

## Cooling after the pulse

![Cooling curves](outputs/fig12_offset_cooling.png)

Fig. 12. (a, b, d, e) Temperature against time after the pulse ends, at the four probe points, for each pulse width and beam position. (c, f) Cooling rate −dT/dt at the hole centre and both edges. Solid lines: beam centred. Dotted: beam at the hole edge.

Cooling has two stages.

1. **The hole relaxes to the web (first 0.1 µs).** The hole centre loses the extra heat it holds over the web, about 45 K, at 10⁸–10⁹ K/s. This takes about 100 ns, close to the 55 ns time of the suspended film. The edges cool more slowly in this stage, because they already sit near the web temperature.
2. **The web cools to the frame (milliseconds).** After about 1 µs the hole and the web cool together, at 10⁶ K/s falling to 10² K/s. This stage sets how long the film stays hot. It lasts much longer after a 10 ms pulse, because the web has had time to heat up.

| Point | Beam | Mean rate, first 1 µs (K/s) | Mean rate, first 100 µs (K/s) | Time to lose 50 % of rise | Time to lose 90 % of rise |
|---|---|---|---|---|---|
| **10 ms pulse** | | | | | |
| Hole centre | centred | 5.6 × 10⁷ | 1.4 × 10⁶ | 82 µs | 6.1 ms |
| Hole centre | at edge | 5.0 × 10⁷ | 1.4 × 10⁶ | 94 µs | 6.3 ms |
| Near edge | centred | 1.8 × 10⁷ | 1.1 × 10⁶ | 163 µs | 7.5 ms |
| Near edge | at edge | 1.9 × 10⁷ | 1.1 × 10⁶ | 146 µs | 7.2 ms |
| Far edge | centred | 1.8 × 10⁷ | 1.1 × 10⁶ | 163 µs | 7.5 ms |
| Far edge | at edge | 1.4 × 10⁷ | 0.9 × 10⁶ | 206 µs | 8.0 ms |
| **300 µs pulse** | | | | | |
| Hole centre | centred | 5.6 × 10⁷ | 1.4 × 10⁶ | 11 µs | 0.36 ms |
| Hole centre | at edge | 5.0 × 10⁷ | 1.3 × 10⁶ | 13 µs | 0.38 ms |
| Near edge | centred | 1.8 × 10⁷ | 1.0 × 10⁶ | 26 µs | 0.49 ms |
| Near edge | at edge | 1.9 × 10⁷ | 1.0 × 10⁶ | 24 µs | 0.47 ms |
| Far edge | centred | 1.8 × 10⁷ | 1.0 × 10⁶ | 26 µs | 0.49 ms |
| Far edge | at edge | 1.4 × 10⁷ | 0.8 × 10⁶ | 34 µs | 0.56 ms |

`outputs/offset_cooling_metrics.csv`, full curves in `outputs/offset_curves.csv`

What the cooling shows:
- **Centre against edge.** The hole centre cools about three times faster than the edges in the first microsecond, in both cases. It starts hotter, and its extra heat flows out to the web first.
- **Beam centred against beam at the edge.** Every rate changes by 25 % or less. Only the far edge clearly slows down (cooling time to 90 % from 7.5 to 8.0 ms at 10 ms). With the beam at the edge, the hole centre drops below the beam-side rim after about 0.1 µs. From then on heat flows from the warm web into the hole on that side. On that side the SiN acts as a heat source, not a sink.
- **Pulse width.** A 300 µs pulse cuts the time to lose 90 % of the rise from 6–8 ms to 0.36–0.56 ms, about 15 times faster, at every point. The first-microsecond rates are the same, because they belong to the hole, which is in steady state for both pulses.

## What this means for the experiment

- Moving the beam toward the edge is not an effective way to change cooling with this 5 µm spot. It mainly tilts the in-hole gradient by about 20 K.
- To freeze intermediate phases, a shorter pulse is the effective knob. It shortens the slow web stage by about 15 times.
- The centre-to-edge line recommended in the summary report still works with a centred beam. The centre is hottest and relaxes fastest, and the edges stay near the web temperature.
- Larger changes would need conditions not modelled here: a beam centred on the web between holes, a much smaller spot, or an uncoated web. Those would change which part heats first.

## Limits

- Nominal inputs only; no Monte Carlo for the 2-D runs. The ranges of the summary report apply to the absolute temperatures.
- Amorphous film (no crystallinity), constant properties, perfect contact between film and SiN.
- The hole edge on the square mesh is a staircase of 0.06 µm steps.

## Reproduce

    python hybrid_offset.py        # about 8 minutes; needs scikit-fem

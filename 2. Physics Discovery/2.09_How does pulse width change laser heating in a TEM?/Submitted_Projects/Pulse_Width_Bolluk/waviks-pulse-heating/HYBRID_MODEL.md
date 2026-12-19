> **Development note, not the submitted result.** The submitted numbers are in `README.md` and `REPORT_2PAGE.pdf`.

# Hybrid heat model

Challenge 2.9 (Waviks) · `hybrid.py` · combines the best-tested parts of our code, Model B's and Model C's

## Short answer

At 9.2 mW, the hybrid model gives the hole-average temperatures below. The 5–95 % range comes from 200 Monte Carlo draws.

| Case | Without crystallinity | With crystallinity |
|---|---|---|
| S1 graphene, 10 ms | 375 K (345–417) | 387 K (352–420) |
| S2 MoSe₂, 10 ms | 543 K (491–593) | 574 K (530–614) |
| S2 MoSe₂, 300 µs | 448 K (414–480) | 466 K (438–495) |
| 300 µs rise lower than 10 ms rise | 39 % (35–42 %) | 39 % (36–42 %) |

In every draw, 300 µs ends cooler than 10 ms at the same power. The difference is 75–113 K without crystallinity and 90–124 K with it. Crystallinity adds about 30 K to MoSe₂ at 10 ms. It hardly changes the pulse-width effect.

## What comes from which code

| Part | Taken from | Why |
|---|---|---|
| Heat solver | Ours (axisymmetric finite volume) | Benchmarked on Zhang 2015 (0.95) and Dolleman 2018 (0.93–0.96). Same as Model B's finite elements within 0.2 %. Fast enough for a Monte Carlo |
| 2-D geometry correction | Model C | Its model draws every hole and the square window. The hybrid multiplies each case by Model C's 2-D / axisymmetric ratio for the same inputs (0.883 for CW, 0.866 for 10 ms, 0.864 for 300 µs) |
| Where the film absorbs | Model C, Model B's "full" case | Every hole is covered. MoSe₂ (or graphene) and the precursor absorb in the hole, over the other holes and on the SiN web. This also fixes the error found in our covered scenario |
| Precursor conducts heat | Model C | Amorphous film, 1.2 W/m·K |
| Heating and cooling curves | Model C | One unit step response per case. Any power and pulse width follow by superposition, T(t) = P [S(t) − S(t − t_on)] |
| Calibration | Ours and Model B | One absorbed-power factor η, refit in every draw, so bare suspended MoSe₂ gives exactly the target K/mW as the hole average |
| Uncertainty | Model B | Monte Carlo over continuous inputs, with the 300 µs and 10 ms results paired in each draw |
| Crystallinity | Ours | Crystalline fraction at 9.2 mW measured from the movies. Film optics from measured WSe₂ data, solved together with the temperature |
| Thermal mass of precursor | Model B | 9 µg/m², about one monolayer of W + 4.2 Se |

## Material properties

| Property | Nominal | Monte Carlo range | Source |
|---|---|---|---|
| MoSe₂ in-plane k | 46 W/m·K | 25–60 | Zhang 2015 measured 59 ± 18; our refit of their data 42–50 |
| Graphene in-plane k | 1200 W/m·K | 600–2500 (log) | Suspended CVD graphene, literature |
| SiN k | 2.5 W/m·K | 1.5–3.5 | Thin LPCVD SiN. × 0.61 (Maxwell factor) for the holes |
| Precursor k, amorphous | 1.2 W/m·K | | Model C |
| WSe₂ k, crystalline (crystallinity version) | 49 W/m·K × f | | 1L WSe₂, Easy et al. |
| MoSe₂ thickness, ρc | 0.65 nm, 1.93 MJ/m³K | | 6980 kg/m³ × 276 J/kg·K |
| Graphene thickness, ρc | 0.335 nm, 1.58 MJ/m³K | | 2260 × 700 |
| Precursor thickness, ρc | 0.97 nm, 2.51 MJ/m³K | | 9300 × 270 (9 µg/m²) |
| SiN thickness, ρc | 200 nm, 2.17 MJ/m³K | | 3100 × 700. × (1 − 0.24) for the holes |
| MoSe₂ absorptance at 785 nm | 6 % | 5–7 % | Starter metadata |
| Graphene absorptance | 2.3 % | 2.1–2.5 % | Starter metadata |
| Precursor absorptance, without crystallinity | 5 % | 3–7 % | Paper's UV-Vis |
| Precursor absorptance, with crystallinity | (1 − f) × 6.1–7.5 % + f × A_WSe₂(T) in the hole. 4.9–7.5 % on the web (stays amorphous) | | Paper's 5 % corrected to a free-standing film and to a film on SiN; A_WSe₂(T) from measured 1L WSe₂ optics |
| Crystalline fraction f at 9.2 mW | graphene 0.14–0.29, MoSe₂ 0.019–0.048 | drawn between the two movie readings | Movie lattice signal (measured and normalised) |
| SiN absorptance | 0.02 % | | Starter metadata |
| Geometry | 2.5 µm holes, 4.5 µm pitch (open fraction 0.24), 0.5 mm window, frame at 298 K | | Starter metadata |
| Beam | 5.2 × 3.7 µm, 1/e² semi-axes | | Starter metadata |
| Interfaces | Perfect contact | | Same in all three codes |
| Calibration target | 17 K/mW, hole average | 15–19 | CW EELS on bare MoSe₂ |

`outputs/hybrid_properties.csv`

## Unscaled rise, scaling factor and scaled rise

"Unscaled" is the model with η = 1, using the same absorptances. "Scaled" is η × unscaled. All values are hole averages per mW of incident power, at the end of the pulse. The calibration case is steady CW. In the crystallinity version the film absorptance depends on temperature, so those per-mW values are the values at 9.2 mW.

**Without crystallinity**

| Case | Unscaled (K/mW) | Scaling factor η | Scaled (K/mW) | At 9.2 mW |
|---|---|---|---|---|
| CW bare suspended MoSe₂ (calibration) | 129.8 (97–200) | 0.131 (0.084–0.180) | 17.0 (15.2–18.8) | |
| S1 graphene, 10 ms | 64.0 (37–93) | 0.131 | 8.4 (5.1–13.0) | 375 K |
| S2 MoSe₂, 10 ms | 203.1 (145–303) | 0.131 | 26.6 (21.0–32.1) | 543 K |
| S2 MoSe₂, 300 µs | 124.2 (92–179) | 0.131 | 16.3 (12.6–19.8) | 448 K |

**With crystallinity**

| Case | Unscaled (K/mW) | Scaling factor η | Scaled (K/mW) | At 9.2 mW | Crystalline fraction, film absorptance in hole |
|---|---|---|---|---|---|
| CW bare suspended MoSe₂ (calibration) | 129.8 (97–200) | 0.131 (0.084–0.180) | 17.0 (15.2–18.8) | | bare MoSe₂ |
| S1 graphene, 10 ms | 73.8 (48–103) | 0.131 | 9.7 (5.9–13.2) | 387 K | 0.21, 5.7 % |
| S2 MoSe₂, 10 ms | 228.8 (177–329) | 0.131 | 30.0 (25.3–34.4) | 574 K | 0.034, 6.9 % |
| S2 MoSe₂, 300 µs | 139.3 (112–194) | 0.131 | 18.3 (15.2–21.4) | 466 K | 0.034, 6.7 % |

Nominal value first, 5–95 % range in brackets. `outputs/hybrid_summary.csv`, every draw in `outputs/hybrid_draws.csv`.

- The calibration is the same in both versions, because it is set on bare MoSe₂ with no precursor.
- The unscaled model makes bare MoSe₂ 130 K/mW, about 7.6 times the measured 17 K/mW. So η = 0.13. This is close to Model C's hand-set 0.113 and Model B's 0.10 for the same picture.
- The coated MoSe₂ heats 1.6 times more per mW than the bare reference at 10 ms (26.6 against 17.0 K/mW). The precursor on the hole and on the web is the reason.

![Hybrid model heating and cooling](outputs/fig9_hybrid.png)

Fig. 9. Hole-average temperature at 9.2 mW for the three cases, nominal inputs. (a) Amorphous film. (b) With the crystalline fraction measured from the movies. Curves come from one unit step response by superposition. In (b) the film absorptance is held at its end-of-pulse value along the curve.

## Hybrid model against the published benchmarks

`hybrid_benchmark.py` runs the hybrid solver and its own inputs on the same tests as before. The 2-D correction factor is a property of the holey grid, so it is not applied to these single-hole or continuous-film tests.

| Test | Inputs | Reference | Hybrid | Hybrid / reference |
|---|---|---|---|---|
| [Zhang 2015](https://doi.org/10.1021/acsami.5b08580), suspended 1L MoSe₂, 0.46 µm spot | Zhang's k = 59 W/m·K | 8.70 K/µW (measured) | 8.29 | 0.95 |
| same | Hybrid's own k = 46 W/m·K (range 25–60) | 8.70 K/µW (measured) | 9.80 (8.20–15.6) | 1.13 (0.94–1.79) |
| Zhang 2015, supported, 0.46 µm spot | Zhang's κ_s = 24, g = 0.09 MW/m²K | 3.99 K/µW (measured) | 6.18 | 1.55 |
| Zhang 2015, supported, 0.62 µm spot | same | 2.57 K/µW (measured) | 4.43 | 1.73 |
| [Dolleman 2018](https://doi.org/10.1103/PhysRevMaterials.2.114008), 1L MoS₂ drum 5 µm | Dolleman's k, ρ, c | 126 ns (measured) | 117 ns | 0.93 |
| Dolleman 2018, drum 8 µm | same | 253 ns (measured) | 243 ns | 0.96 |
| SiN membrane settling, 0.5 mm window | Hybrid covered grid | 13.7 ms (Snell et al. formula) | 10.5 ms | 0.77 |
| Wu 2018 Waviks simulation, AgNi on SiO₂, 22.2 mW, 200 µs | Wu's Table 1 | 870 K rise (simulation) | 1021 K | 1.17 |
| Wu 2018, 12.8 mW, 200 µs | same | 500 K | 589 K | 1.18 |
| Wu 2018, 36.5 mW, 200 µs | same | 1425 K | 1678 K | 1.18 |
| Wu 2018, 36.5 mW, 20 µs | same | 1290 K | 1582 K | 1.23 |

`outputs/hybrid_benchmark.csv`

![Hybrid benchmark](outputs/fig10_hybrid_benchmark.png)

Fig. 10. Hybrid model over the reference for each benchmark. Circles are measured experiments, the square a formula, triangles a published simulation. The bar shows the hybrid's MoSe₂ conductivity range (25–60 W/m·K). Grey band ±10 %.

What this shows:
- **The solver passes the experiments.** With the authors' own inputs, the hybrid reproduces Zhang's suspended measurement within 5 % and Dolleman's time constants within 4–7 %. The superposition path used for the heating curves gives the same time constants as before.
- **The hybrid's own MoSe₂ conductivity is a fair choice.** With k = 46 W/m·K it predicts Zhang's measurement 13 % high. With Zhang's support values, an exact match needs k = 55 W/m·K. With our refit of their support values it needs 42–50 W/m·K. The nominal 46 sits inside that window. The low end of the range (25 W/m·K) is 1.79 times too hot, so the low-k draws are the least likely ones. They also give the hottest TEM temperatures.
- **The supported-flake mismatch is in Zhang's fitted values,** not in the solver. All three team codes give the same 1.55–1.73.
- **SiN settling is 23 % faster than the formula.** The formula counts bare SiN only. In the hybrid the film also conducts on the web, and that adds about 10 % to the web's conductance. The holes count and the disk shape do the rest. The millisecond scale, which causes the pulse-width effect, is the same.
- **Against the Wu 2018 simulation, the hybrid is 17–23 % hot.** Model B's solver gave the same 17–23 %. So both solvers disagree with that simulation by the same amount. Model B's analysis points to the beam definition in Wu's model (a 1.8 times wider beam fits it), or temperature-dependent conductivity in their model. It is a simulation, not a measurement.

## Assumptions to state in the submission

- The 300 µs case has no movie. It takes the same film state as the MoSe₂ movie at 9.2 mW, which assumes it follows the same staircase.
- In the crystallinity version, only the film in the imaged hole crystallises. The film over the other holes and on the web stays amorphous, because it runs cooler.
- Where the temperature equation has more than one solution in the crystallinity version, the lowest is taken, because the film heats up step by step.
- The graphene case uses the MoSe₂ 10 ms 2-D correction factor.
- Regime III (film breaking up) starts above 9.2 mW in both movies, so it does not enter here.

## Reproduce

    python hybrid.py

About 30 seconds. `python hybrid_benchmark.py` runs the benchmarks (a few seconds). Both need `outputs/team_same_inputs.csv` (from `team_benchmark.py`) and `outputs/staged_film_states.csv` (from `run_all.py`).

> **Development note, not the submitted result.** The submitted numbers are in `README.md` and `REPORT_2PAGE.pdf`.

# Three team codes compared and benchmarked

Challenge 2.9 (Waviks) · ours (`heatmodel.py`), Model B's (`fem_membrane.py`, `pulse_heating.py`), Model C's (one scikit-fem file)

All three codes were written by Team UConn. "Ours" is the code the submitted model is built on. Models B and C are in `earlier_models/`.

## Short answer

All three solvers are correct. With the same inputs, ours and Model B's agree within 0.2 %, and Model C's 2-D model is 12 % cooler. All three give the same pulse-width effect: the 300 µs rise is 0.65 of the 10 ms rise. On two published experiments they agree with each other within 1–2 % and with the measurement within 5–7 % (Model C's mesh 10–17 % on the drum test).

So the different hackathon numbers do not come from the solvers. They come from three choices: where the film absorbs, how the code is calibrated, and which temperature is reported (hole centre or hole average).

The comparison also found one error in our code. In our "every hole covered" scenario, MoSe₂ absorbed only over the holes, not where it lies on the SiN web. Fixing it moves our covered-case result close to Model B's and Model C's (table in section 5).

## 1. The three codes at a glance

| | Ours | Model B | Model C |
|---|---|---|---|
| Geometry | Axisymmetric: imaged hole + holey SiN web as one smoothed layer, out to the Si frame (equal-area disk, r = 282 µm) | Same as ours | True 2-D: the whole 500 × 500 µm window, every hole drawn on a square lattice |
| Numerical method | Finite volume, backward Euler, banded solver | Linear finite elements (P1), backward Euler, banded solver | Linear finite elements (P1) in scikit-fem, backward Euler, sparse solve at every step |
| Beam | Elliptical Gaussian, averaged around the axis | Same, closed form | Full ellipse, not averaged |
| Where the film absorbs | Scenario choice: hole only, precursor on the web, neighbouring holes covered | Two cases: hole only, or film everywhere | Film everywhere, plus SiN 0.02 % |
| Calibration to 17 K/mW | One factor fitted per scenario, hole average | One factor fitted per draw, hole average | Fixed factor 0.1132, set by hand; gives 17.5 K/mW at the hole centre, 14.9 K/mW as hole average |
| Reported temperature | Hole average (centre and rim also) | Hole average (centre and edge also) | Hole centre (one node) |
| Uncertainty | 64 structural scenarios, 24 kept as plausible | Monte Carlo, 300 draws × 2 cases, with paired 300 µs / 10 ms differences | Absorptance band only (low, nominal, high) |
| Checks against itself | Zero power, analytic sheet solution, grid and time-step halving, radiation | Zero power, analytic disc, decay-mode time, energy balance, mesh convergence | Zero power, CW printed but not fitted |
| Checks against outside data | Zhang 2015 and Dolleman 2018 experiments, Snell formula | Wu 2018 Waviks simulation (a simulation, not a measurement) | None |
| Extra physics | Film stages, composite optics, movie crystallinity, staged model, interface and strain, cooling, Se loss | One-temperature model of the brief, interface sweep (two sheets), power ladder, Arrhenius thermal budget, beam-width diagnosis | Through-thickness profile with Kapitza resistances, interactive dashboard |

## 2. Main differences in approach

- **Geometry.** Ours and Model B's are the same idea, written two ways (finite volume and finite element). Model C draws every hole. That is closer to the real grid, but the tensor mesh does not follow the hole edges, so each edge is a staircase.
- **Absorption.** This is the biggest difference. Model C and Model B's "full" case let the film absorb everywhere under the beam. Our nominal scenario lets only the imaged hole carry MoSe₂, with precursor on the web.
- **Calibration.** Ours and Model B's refit the factor whenever an input changes, so the CW check stays at 17 K/mW. Model C's factor is fixed. If someone changes k or the absorptance, its CW check drifts with no warning.
- **Observable.** Model C reports the hole centre. That is 40 K hotter than the hole average for MoSe₂ at 10 ms in its own model.
- **Uncertainty.** Ours spans model choices (wide ranges). Model B's spans continuous inputs inside two pictures (narrower ranges, and a strong paired result). Model C's spans absorptance only.

## 3. Strong and weak sides

**Ours**
- Strong: covers the structural choices that matter most, and says which one sets the width of the range. Benchmarked against two experiments. Most physical extensions (stages, optics, movies).
- Weak: the error found here (MoSe₂ on the web did not absorb in the covered scenario). A smoothed web, which our own 2-D check and Model C's code both show is about 10–12 % too hot when the holes are covered. Wide ranges that are hard to explain. Many modules, so mistakes are easier to make.

**Model B**
- Strong: clean finite-element solver with the best self-tests. Shows clearly why the brief's one-temperature model gives no pulse-width effect and the membrane model does. The paired Monte Carlo answers the overlap question well: 300 µs is cooler in every draw, by 31–113 K. Useful extras (interface sweep, thermal budget, beam-width diagnosis).
- Weak: validated against a simulation, not an experiment (its solver runs 17–23 % above Wu 2018). Same smoothed web as ours. The median mixes two absorption pictures. Graphene enters as a conductance ratio (30, range 3–140) to MoSe₂, not as graphene's own conductivity. No heat loss to a substrate, so it cannot model a supported flake without changes.

**Model C**
- Strong: the only true 2-D geometry, with the real ellipse and real holes. Pulse results for any power or pulse width come instantly from two stored unit responses. The dashboard is good for the demo. The through-thickness check shows the film is isothermal through its thickness.
- Weak: the calibration factor is fixed by hand and not linked to the inputs. It reports one centre node. The mesh is coarse near the hole edges and between 1.5 and 7.5 µm (0.3 µm spacing). The first time step is 100 ns, longer than the 55 ns membrane time, so the start of the heating curve is not resolved. The band covers absorptance only (graphene has no band). No substrate heat loss.

## 4. Benchmark against published experiments

Each code was run through its own solver, mesh and boundary condition (`team_benchmark.py`). "As written" changes only inputs. "With substrate" adds the two terms the Zhang experiment needs and none of the codes had: a supported conductance different from the suspended one, and heat loss to the substrate (g). For Model B and Model C they were added with their own element formulas.

| Test | Measured | Ours | Model B | Model C | Model C, 3× finer mesh |
|---|---|---|---|---|---|
| [Zhang 2015](https://doi.org/10.1021/acsami.5b08580), suspended 1L MoSe₂, rim held at room temperature (as written) | 8.70 K/µW | 5.35 (0.61) | 5.35 (0.61) | 5.18 (0.60) | 5.30 (0.61) |
| Zhang 2015, suspended, with substrate | 8.70 K/µW | 8.29 (0.95) | 8.29 (0.95) | 8.19 (0.94) | 8.27 (0.95) |
| Zhang 2015, supported, 0.46 µm spot, with substrate | 3.99 K/µW | 6.18 (1.55) | 6.18 (1.55) | 6.16 (1.54) | 6.18 (1.55) |
| Zhang 2015, supported, 0.62 µm spot, with substrate | 2.57 K/µW | 4.43 (1.73) | 4.43 (1.73) | 4.42 (1.72) | 4.43 (1.73) |
| [Dolleman 2018](https://doi.org/10.1103/PhysRevMaterials.2.114008), 1L MoS₂ drum 5 µm, time constant | 126 ns | 117 (0.93) | 118 (0.94) | 104 (0.83) | not run |
| Dolleman 2018, drum 8 µm | 253 ns | 244 (0.96) | 244 (0.96) | 228 (0.90) | not run |

Model / measured in brackets. `outputs/team_benchmark.csv`

![Team benchmark](outputs/fig8_team_benchmark.png)

Fig. 8. (a) Model over measured for the three codes on the published experiments. The grey band is ±10 %. (b) The same TEM inputs in all three codes: hole-average rise per mW at the end of a 10 ms and a 300 µs pulse (MoSe₂ + precursor, every hole covered, film absorbing everywhere, no calibration).

What the benchmark shows:
- **Suspended membrane.** With the substrate terms, all three codes reproduce Zhang's measurement within 5–6 %. With the rim simply held at room temperature, all three are 40 % low. So a code needs the supported region and its heat loss to reproduce this experiment. On our TEM grid that role is played by the SiN web, which all three codes include.
- **Supported flake.** All three codes give the same numbers, 1.5–1.7 times above Zhang's measurement with Zhang's own κ_s and g. Since the codes agree, this is about Zhang's fitted values, not about the solvers (refit in REPORT.md).
- **Transient.** Ours and Model B's reproduce Dolleman's time constants within 4–7 %. Model C's code is 10–17 % fast on this test because its mesh is coarse (0.3 µm) where the drum edges fall. On the TEM grid its hole edge sits in its fine region, and the finer mesh changed its Zhang result by only 1–2 %.
- **Without changes, Model B's and Model C's codes cannot model a supported flake.** There is no heat path to the substrate, so the heat must travel tens of µm to the domain edge. They come out 10–25 times too hot, and the number depends on where the edge is put.

## 5. Same TEM inputs in all three codes

Inputs: bare MoSe₂ (k = 25 W/m·K, A = 6 %), SiN k = 2.8 W/m·K, every hole covered, film absorbing everywhere, no calibration. `outputs/team_same_inputs.csv`

| Code | CW, hole centre (K/mW) | CW, hole average (K/mW) | + precursor: 300 µs / 10 ms rise |
|---|---|---|---|
| Model C (2-D, holes drawn) | 154 | 131 | 0.65 |
| Model B (smoothed web) | 172 | 148 | 0.65 |
| Ours (smoothed web) | 172 | 149 | 0.65 |
| Ours as it was configured (MoSe₂ on the web not absorbing) | 93 | 70 | |

- Ours and Model B's agree within 0.2 %. They solve the same model, so this checks the coding.
- Model C's is 12 % cooler. Drawing the holes and using a square window lets more heat out than the smoothed disk. This matches our own 2-D check (smoothed model about 10 % too hot when the holes are covered).
- The pulse-width ratio is the same in all three. **The pulse-width effect does not depend on which code is used.**

**Our covered scenario, before and after the fix** (report's nominal inputs, every hole covered, calibrated to 17 K/mW; `outputs/team_film_on_web.csv`):

| | Calibration factor | Graphene 10 ms | MoSe₂ 10 ms | MoSe₂ 300 µs | 300 µs rise lower by |
|---|---|---|---|---|---|
| Before (MoSe₂ absorbs only over holes) | 0.26 | 493 K | 702 K | 558 K | 36 % |
| After (MoSe₂ also absorbs on the web) | 0.11 | 403 K | 549 K | 453 K | 38 % |

After the fix our calibration factor (0.11) is almost the same as Model C's hand-set factor (0.113).

## 6. Each code's own hackathon numbers at 9.2 mW

| Case | Ours, plausible scenarios (nominal) | Model B, membrane model, median (5–95 %) | Model C, hole average (band) | Model C, centre |
|---|---|---|---|---|
| S1 graphene, 10 ms | 339–837 K (665) | 357 K (314–432) | 387 K | 389 K |
| S2 MoSe₂, 10 ms | 541–965 K (818) | 562 K (505–627) | 517 K (497–537) | 557 K |
| S2 MoSe₂, 300 µs | 478–737 K (644) | 487 K (432–567) | 440 K (427–453) | 480 K |

`outputs/team_own_results.csv`

Why they differ:
- **Our nominal is hotter** because it puts precursor on the web but no MoSe₂ on the other holes. The calibration then gives a large absorption factor (0.43 in that scenario), and the precursor on the web gets all of it. When all holes are covered and the film absorbs everywhere, our result (549 / 453 K) falls between Model C's (517 / 440 K) and Model B's "full" case (553 / 463 K).
- **Model C's centre numbers are 40 K above its own hole average.** Compare hole averages across codes.
- **Graphene** depends mostly on graphene's conductivity, which each code treats differently (ours 600 or 2500 W/m·K, Model C 600, Model B a ratio to MoSe₂).
- **All three agree on the answer.** 300 µs is cooler than 10 ms at the same power: ours 15–37 %, Model B's 12–40 % of the rise (rise ratio 0.60–0.88 over all draws, 0.59–0.70 when the film absorbs everywhere), Model C's 30 % (centre) to 35 % (hole average).

## 7. Suggestion for the final submission

1. Use one physical picture for the headline: every hole covered, film absorbing everywhere, calibrated to 17 K/mW as the hole average, hole average reported. All three codes then give MoSe₂ about 520–555 K at 10 ms and 440–465 K at 300 µs (ours after the fix 549 / 453 K, Model B's "full" case 553 / 463 K, Model C's hole average 517 / 440 K).
2. Keep each code for what it does best. Model C's 2-D model as the geometry check (−12 %) and the live demo. Model B's paired Monte Carlo for the overlap question. Our scenario ensemble and benchmarks for robustness and credibility, and our physical extensions as the secondary part.
3. Fix Model C's calibration so it is refit from the inputs, and report its hole average.
4. Add the substrate heat-loss term (a few lines, as in `team_benchmark.py`) if any code will be used on supported flakes.

## Reproduce

    python team_benchmark.py --model-b ../earlier_models/model_b --model-c ../earlier_models/model_c/model_c_sim.py

About 2 minutes. Needs scikit-fem for Model C's code. Writes `outputs/team_*.csv` and `outputs/fig8_team_benchmark.png`.

Today's fix in our own benchmark: the supported-flake case in `benchmarks.py` had put all absorbed power at one point. It now absorbs over the whole spot, and the supported result changed from 2.05–2.31 to 1.55–1.73 times the measurement.

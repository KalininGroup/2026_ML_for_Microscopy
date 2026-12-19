> **Development note, not the submitted result.** The submitted numbers are in `README.md` and `REPORT_2PAGE.pdf`.

# How does pulse width change laser heating in a TEM?

Waviks challenge 2.9 · ML for Microscopy Hackathon 3 · data from Liu et al., *ACS Nano* 15, 8638 (2021)

## Answer in one paragraph

Yes, a 300 µs pulse is worth testing on MoSe₂ at the same 9.2 mW. The suspended layer itself reaches its steady temperature within about 55 ns, so both pulse widths heat it fully. The slow part is the holey SiN support: once the amorphous WSeₓ precursor coats it, it absorbs light under the whole beam and keeps warming for milliseconds. A 300 µs pulse stops before the support catches up. This holds in every film stage seen in the movies, from amorphous to crystalline to damaged (Fig. 5). In every calibrated scenario the end-of-pulse rise on MoSe₂ is 15–37 % lower than with 10 ms (39–229 K lower), and the time spent hot is 33 times shorter. The brief's one-temperature model cannot see this. With the region taken as the suspended film, its time constant is 55 ns and it gives the same 585 K for both pulse widths.

## Model

Two models are in `heatmodel.py`.

1. **Conduction model (main).** Radial finite-volume heat conduction in two zones: the suspended layer over the imaged 2.5 µm hole, and the perforated 200 nm SiN membrane out to the Si frame at 298 K. The 0.5 mm square window is modelled as a disk of equal area. The heat source is the elliptical Gaussian beam (a = 5.2 µm, b = 3.7 µm), averaged around the hole centre, times the local absorptance. Time stepping is implicit.
2. **One-temperature balance** from the brief, C dΔT/dt = P_abs − GΔT, for the suspended hole. G comes from the CW check.

Geometry and absorptances come from `published-exposure-metadata.csv` (rows S1-c and S2-c). The code asserts that they match.

## The two checks

| Check | Result |
|---|---|
| Zero power stays at 298 K | max rise 0.0 K |
| Solver against the analytic sheet solution | 0.008 % error |
| Twice finer grid, twice finer time steps | 0.2 %, 0.07 % change |
| Radiation compared with conduction | 0.2 % (neglected) |
| CW rise of bare MoSe₂, before calibration | 29–226 K/mW, against 17 K/mW measured |

The uncalibrated model is 1.7–13 times too hot (Fig. 2). We fit one knob per scenario so that the hole-average CW rise is exactly 17 K/mW. Two knobs are tried: an absorbed-power factor η, or a factor on every thermal conductance. They give the same steady state but different time constants. **The CW data fix P_abs/G but not C/G, so the pulse-width answer depends on which assumption is right.** That is why we report ranges.

![CW check](outputs/fig2_cw_check.png)

Fig. 2. (a) Published EELS exciton energy against CW power on bare MoSe₂ (77 K mount). (b) Uncalibrated model rise per scenario group; the line is 17 K/mW.

**Fitted values.** We keep scenarios whose knob is within 4 times of the published inputs (η ≥ 0.25 or conductance factor ≤ 4). All of them read a and b as 1/e² radii. Reading them as diameters needs 5–13 times less absorbed power, so the CW data argue against it.

**Scenario axes:**
- beam a, b read as radii or diameters
- only the imaged hole carries MoSe₂, or every hole does
- precursor absorbs on the SiN web, or not
- k of MoSe₂ 20 or 60 W/m·K; k of graphene 600 or 2500 W/m·K
- MoSe₂ absorptance 5 or 7 %
- which knob is fitted

## Solver benchmarks against published experiments

The two checks above test the code against itself and against the one CW temperature. Here the same solver is run on two published laser-heating experiments on suspended monolayers, using the authors' own geometry and material values, and compared with what they measured (`benchmarks.py`, `outputs/benchmarks.csv`).

| Benchmark | What was measured | Measured | Our solver | Model / measured |
|---|---|---|---|---|
| [Zhang et al. 2015](https://doi.org/10.1021/acsami.5b08580): 1L MoSe₂ over a 2.5 µm hole, CW laser, Raman thermometry | Temperature rise per absorbed µW, suspended, 0.46 µm spot | 8.70 K/µW | 8.29 K/µW | 0.95 |
| [Dolleman et al. 2018](https://doi.org/10.1103/PhysRevMaterials.2.114008): 1L MoS₂ drums, modulated laser | Thermal time constant, 5 µm drum | 126 ns | 117 ns | 0.93 |
| same | Thermal time constant, 8 µm drum | 253 ns | 244 ns | 0.96 |
| Holey SiN web, 0.5 mm window | Frame-limited settling time, against the formula that matched measured SiN membranes ([Snell et al.](https://arxiv.org/abs/2110.00080)) | 13.7 ms (formula) | 11.5 ms | 0.85 |

`outputs/benchmarks.csv`

What the benchmarks show:
- **Steady state, same material and same hole size.** With Zhang's thermal conductivity (59 W/m·K) and support values, the solver reproduces the measured rise within 5 %. With their supported values (κ_s = 24 W/m·K, g = 0.09 MW/m²·K), our solver puts the supported-flake rise 1.5–1.7 times above their measurement; Model B's and Model C's solvers give the same numbers (see CODE_COMPARISON.md). Refitting their two supported points gives κ_s = 16 W/m·K and g = 0.12–0.24 MW/m²·K, depending on how their spot size is defined. With those, their suspended point gives κ = 42–50 W/m·K, inside their 59 ± 18 W/m·K.
- **Transient behaviour of a suspended monolayer.** The solver reproduces the measured nanosecond time constants within 4–7 %. A suspended monolayer drum a few µm across settles in about 100–250 ns. Scaled to our 2.5 µm MoSe₂ hole, that is tens of nanoseconds, as our model finds. So the membrane itself cannot make 300 µs and 10 ms differ, and the slow part must come from the support.
- **Slow support mode.** The holey web in our model settles on the millisecond scale given by the frame-limited conduction formula that matched measured SiN membranes, within 15 % (disk against square window).

**Three team codes.** Model B's and Model C's solvers were run on the same benchmarks and the same TEM inputs (`CODE_COMPARISON.md`, Fig. 8). All three agree with the measurements and with each other. With the same inputs they give the same pulse-width effect (300 µs rise = 0.65 of the 10 ms rise). The comparison found that our "every hole covered" scenario let MoSe₂ absorb only over the holes, not on the SiN web; with that fixed, the covered case gives 549 K (10 ms) and 453 K (300 µs) for MoSe₂.

**What this means for our higher temperatures.** The solver passes on steady and transient benchmarks, so the code is not what makes our coated-film temperatures higher than the paper's estimates. Two inputs do:
- **The coated film absorbs more than bare MoSe₂.** The paper's temperatures (for example 160 °C at 8 mW) apply the bare-MoSe₂ measurement to the coated film. Our model reproduces that bare value exactly by calibration. The precursor adds absorption in the hole and on the SiN web, and that heat is what raises our numbers.
- **The calibration itself is a correction of 1.7–13 times.** Before fitting, the solver predicts more heating of bare MoSe₂ than the CW EELS measurement shows. The benchmarks point to the inputs rather than the solver: the power actually reaching the sample, the spot size, MoSe₂'s absorption at 785 nm on a 77 K mount (its exciton sits above the laser energy when cold, so a cold sample should absorb less than at room temperature), or the EELS temperature scale. The paper does not measure these, so the calibration absorbs them.

## Results: 9.2 mW, start 298 K (Fig. 1)

End-of-pulse temperature, averaged over the imaged hole, for the plausible scenarios:

| Case | End of pulse (K) | Nominal (K) | Fraction of steady state reached |
|---|---|---|---|
| S1 graphene, 10 ms | 339–837 | 665 | 0.86–1.00 |
| S2 MoSe₂, 10 ms | 541–965 | 818 | 0.88–0.99 |
| S2 MoSe₂, 300 µs | 478–737 | 644 | 0.55–0.85 |

`outputs/case_summary.csv`

![Heating and cooling at 9.2 mW](outputs/fig1_heating_cooling.png)

Fig. 1. Hole-average temperature against elapsed time for the three cases, nominal scenario, linear (a) and log (b) time. The dotted line is the brief's one-temperature model. Shaded bands span the plausible scenarios.

**Why the 10 ms and 300 µs ranges overlap (541–737 K).** Each range spans the same uncertain inputs: absorbed power, conductances and beam definition. Within any single scenario, 300 µs is always lower, by 15–37 %. That is 24–37 % when the precursor absorbs on the web and 15–33 % when it does not. The overlap is shared uncertainty about the absolute level, not doubt about the direction.

**Where the heat comes from.** The beam is about four times wider than the hole, so only 15 % of it falls on the hole. Bare SiN absorbs almost nothing, under 1 % of the hole's rise. But the precursor coats the SiN too. Then 64–81 % of the absorbed light lands on the SiN web, and that warm web supplies 34–56 % of the MoSe₂ hole rise at 10 ms (52–71 % on graphene). The web heats over milliseconds, so this is the source of the pulse-width effect (`extra_checks.py`, `outputs/extra_checks.csv`).

**Cooling.** Both cases cool to 10 % of their rise within 9 ms. At 0.5 Hz nothing carries over to the next pulse.

**What drives the size of the ranges.**
- **Absorbed power.** Neighbouring holes and precursor on the SiN raise how much heat goes into the support.
- **Heat loss.** A higher graphene or MoSe₂ conductivity lowers the in-hole gradient.
- **Graphene.** It is very conductive, so its temperature is almost all support heating. That is why its range is the widest.

**Consistency with the paper.**
- SI Fig. S4 needed a single 300 µs pulse at 28 mW to crystallize films like those made with 10 ms steps up to 13.5 mW. That is a 2.1 times higher power.
- Our model says matching the end-of-pulse temperature needs 1.2–1.6 times more power at 300 µs. Shorter time at temperature plausibly explains the rest.
- At 14.1 mW, where WSe₂ starts to dewet on MoSe₂, we predict 670–1321 K. The paper's decomposition onset (above 773 K) falls inside that range.

## Movies at 9.2 mW (Fig. 4)

- **S1, graphene, frame 78.** A 96 px box was picked by scanning for the strongest 0.55–0.9 nm periodicity. The layered fringes repeat every 0.74 nm (FFT) and 0.77 and 0.74 nm (line profile, scale 0.0298 nm/px from the 5 nm bar). These are the "vertically aligned" Regime I intermediates the paper reports at 0.70–0.74 nm. Predicted temperature: 339–837 K.
- **S2, MoSe₂, frame 78.** The FFT of a 384 px region shows one strong pair of lattice spots at 0.254 nm (scale 0.0592 nm/px from the 10 nm bar). This is consistent with MoSe₂/WSe₂ {100} planes (0.284 nm) foreshortened by the 40° grid tilt, which projects them to 0.22–0.28 nm. Predicted temperature: 541–965 K at 10 ms, 478–737 K at 300 µs.

![Movie regions at 9.2 mW](outputs/fig4_movies_9p2mW.png)

Fig. 4. (a) S1 frame 78 with the analysed box and line. (b) Line profile across the fringes. (c) S2 frame 78 with the FFT region. (d) Its FFT, with the lattice spots circled.

`outputs/movie_frame_predictions.csv` gives a predicted temperature range for every frame of both movies. These are predictions, not measurements.

## Stretch goal: centre-to-edge difference at the end of 300 µs (Fig. 3)

| Substrate | Centre minus hole edge |
|---|---|
| MoSe₂ | 101–326 K (nominal 203 K) |
| Graphene | 2–24 K |

For MoSe₂ the difference is the same at 300 µs and 10 ms, because the membrane settles in nanoseconds. It does not change the recommendation. It does mean the follow-up must image the same spot (the hole centre) for both pulse widths, because a region near the rim sits 100–300 K cooler. The drop also depends on the film stage. It falls to 39–142 K once the WSe₂ is crystalline and conducts heat (see Film stages).

![End-of-pulse radial profile](outputs/fig3_end_of_pulse_profile.png)

Fig. 3. MoSe₂ temperature against radius at the end of the 10 ms and 300 µs pulses. Lines are the nominal scenario, bands span the plausible scenarios, and the dotted line marks the hole edge.

## Recommendation and the measurement that could change it

**Follow-up test.** On a MoSe₂ grid, repeat the published power staircase (5 pulses per step at 0.5 Hz) with 300 µs pulses. Record the power at each regime change: first nanodomains (6 mW at 10 ms), epitaxial alignment in SAED (13.5 mW) and dewetting (beyond 14 mW). The paper already used 300 µs pulses for its Fig. 6 on domain rotation, but did not compare these thresholds. The model predicts the thresholds move up by 1.2–1.6 times if the peak temperature controls them. A larger shift points to kinetics (time at temperature).

**Measurement that could change it.** End-of-pulse EELS exciton thermometry on the coated MoSe₂ hole, 300 µs against 10 ms at the same power. If the two match, the support is not heating and pulse width changes only the time at temperature. The support could also be checked directly: a temperature reading on the precursor-coated SiN next to the hole would separate the two calibration knobs.

## Physical checks against the experiment

These go beyond the brief. Each uses an observation from the paper or the movies to test the model, and none changes the answer.

### Film stages: crystallization, then damage (Fig. 5)

In both movies the film keeps changing as the power steps up. The paper groups the changes into three regimes:
- **Regime I.** The amorphous film turns into defective nanocrystals and small 2D domains. On MoSe₂ this starts at 6 mW.
- **Regime II.** The film becomes planar, epitaxial WSe₂. This happens by 13.5 mW on MoSe₂ and between 13.4 and 17.1 mW on graphene.
- **Regime III.** The film loses Se and dewets into W-rich particles. This starts beyond 14 mW on MoSe₂ and between 17.1 and 20 mW on graphene.

The paper notes that each change happens on the first pulse at a new power and does not grow over the next four pulses. So each stage is set by the peak temperature of a pulse, not by accumulated dose. This fits the model. The film is back at 298 K within 9 ms, long before the next pulse 2 s later.

A stage changes two model inputs: how much light the film absorbs, and how well it carries heat sideways. We re-ran the 24 plausible scenarios with stage-specific values:
- **Conduction.** Crystalline 1L WSe₂ conducts heat. We use 49 W/m·K, measured on suspended 1L WSe₂ (Easy et al., arXiv:2011.00730). The amorphous film is taken as non-conducting.
- **Absorption.** Crystalline WSe₂ absorbs differently at different temperatures. At room temperature its A exciton sits above the 785 nm photon (1.58 eV), and the exciton moves down as the film heats. A published Varshni fit (Arora et al., arXiv:1503.01682) puts the crossing at about 516 K, which is inside Regime II. We bracket it with 2 % (below the exciton) and 10 % (at the exciton). Both values are our picks, not measurements.
- **Damage.** Dewetting either removes the film from the hole (0 %) or leaves W-rich particles that absorb more (our pick, 10 %).

| Film state (MoSe₂, 9.2 mW) | 10 ms (K) | 300 µs (K) | 300 µs lower by | Centre minus edge (K) |
|---|---|---|---|---|
| As deposited / Regime I (amorphous, nanodomains) | 541–965 | 478–737 | 15–37 % | 101–326 |
| Regime II, crystalline WSe₂ below exciton (2 %) | 412–851 | 381–644 | 23–40 % | 39–66 |
| Regime II, hot WSe₂ at exciton (10 %) | 512–1055 | 455–790 | 23–38 % | 83–142 |
| Regime II, web crystallized too | 412–627 | 381–513 | 23–38 % | 39–66 |
| Regime III, film dewetted away | 438–819 | 392–627 | 15–39 % | 50–163 |
| Regime III, W-rich particles (10 %) | 642–1112 | 553–847 | 15–36 % | 151–489 |

`outputs/stage_effects.csv`

What the stages change:
- **Absolute temperature: a lot.** At the same 9.2 mW, the end-of-pulse temperature moves between about 410 and 1110 K depending on the film state. The main results table holds for the as-deposited film (Regime I) only.
- **Pulse-width answer: no.** In every stage, 300 µs is cooler than 10 ms, by 15–40 %. After crystallization the effect is slightly larger (23–40 %). The film's own heating falls and the support's share grows.
- **Stretch-goal answer: yes.** Crystalline WSe₂ carries heat to the rim, so the centre-to-edge drop falls from 101–326 K to 39–142 K. Absorbing W-rich particles raise it to 151–489 K.
- **A possible runaway.** A hot crystalline film absorbs more as its exciton moves toward the laser. That feedback could make Regime II narrow and the jump to damage sudden. On MoSe₂ the window is only 13.5 to 14 mW. Solving temperature and temperature-dependent absorption together supports this (Appendix A2).

**Check from the damage thresholds.** Damage starts at a higher power on graphene (17.1–20 mW) than on MoSe₂ (13.5–14.9 mW). Suppose damage begins at the same film temperature on both. Then the ratio of onset powers, 1.15–1.48, should equal the ratio of heating per mW, MoSe₂ over graphene. The plausible scenarios give 1.17 to 7.3. Only 44 of 144 scenario and film combinations fall inside the observed window, and 40 of those 44 have the precursor absorbing on the SiN web. That is the support-heating case, where 300 µs helps most (24–36 % lower in those scenarios). So the observed thresholds point the same way as the recommendation. The check rests on the same damage temperature on both substrates, which is not certain. `outputs/stage_damage_ratio_check.csv` gives the details.

**The paper's own temperature estimate.** The paper applies the bare-MoSe₂ CW scale (17 K/mW) to the coated film. That gives about 160 °C at 8 mW and crystallization below 300 °C. Its argument (Note S1) is that the precursor absorbs and stores heat per thickness like MoSe₂. That argument holds for heat stored during a very short pulse, but not at steady state. At steady state the temperature is absorbed power divided by heat loss. The amorphous precursor adds absorption but no conduction, and it also heats the SiN web. So the model puts the coated film hotter: 456–733 K at 6 mW, where nanocrystals first appear on MoSe₂. The E-chip runs held the film for minutes and found Regime I at 160 °C and Regime II at 300 °C. A 10 ms pulse gives far less time, so a higher temperature for the same change is expected. The paper also says simulations show steady state is reached within 300 µs. That holds for the suspended film alone (55 ns), but not once the coated support heats. That difference is the whole pulse-width effect here.

![Film stages](outputs/fig5_stages.png)

Fig. 5. (a) End-of-pulse hole-average temperature against power for 10 ms pulses, as-deposited film. Lines are the nominal scenario and bands span the plausible scenarios. Bars at the top show the regimes seen in the movies. Dotted lines mark the E-chip regime temperatures and the WSe₂ decomposition onset. (b) MoSe₂ at 9.2 mW for each film state, 10 ms against 300 µs, ranges over the plausible scenarios. Numbers on the right are the paired reductions.

### One single 300 µs pulse against the staircase (Fig. S4)

In Fig. S4 a single 300 µs pulse at 28 mW gave the same clean crystalline film as the 10 ms staircase. The model puts that pulse at 846–1634 K, hotter than the 10 ms steps that gave epitaxy (654–1277 K at 13.5 mW) or dewetting (691–1379 K at 14.9 mW). A hotter but shorter pulse avoided damage. So time at temperature, not only peak temperature, controls Se loss and dewetting. That supports testing shorter pulses (`outputs/extra_checks.csv`).

### The precursor's absorption was measured on quartz

The paper's 5 % for the amorphous precursor comes from UV-Vis on quartz. Quartz lowers the light field at its surface, so the same film free-standing absorbs 6.1–7.5 %, and on the 200 nm SiN membrane 4.9–7.5 % (thin-film optics, `composite.py`). With these values the end-of-pulse ranges become 546–1203 K (MoSe₂, 10 ms), 482–884 K (MoSe₂, 300 µs) and 344–1071 K (graphene). The low ends barely move, and 300 µs stays 15–38 % cooler.

## Limitations

- **Calibration temperature.** The CW calibration was done on a 77 K mount and is applied here as a rise above 298 K, as the paper itself does. Conductivities change with temperature, and absorptance shifts as the exciton redshifts.
- **Fixed absorptance within a pulse.** Film stages are modelled as separate states (Fig. 5). The 2 % and 10 % picks are compared with measured optics in Appendix A2.
- **Edge contact.** No thermal contact resistance is included between the 2D layer and the SiN.
- **Interlayer contact.** The main runs assume perfect thermal contact between the film and its substrate. Appendix A1 shows this holds within 5 K for 2D/2D contacts of 3 MW/m²K or more.
- **Material values.** Thin-layer properties and the SiN conductivity (2.5 W/m·K) are typical literature values, not measured on these grids.

Further checks are in `APPENDIX.md`: the two-layer interface and strain (A1), heterostructure optics (A2), a stage-resolved model with the film state measured in the movies (A3), and smaller review questions (A4). None of them changes the answer.

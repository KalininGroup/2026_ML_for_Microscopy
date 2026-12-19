# ThermoPulse: how does pulse width change laser heating in a TEM?

Microscopy Hackathon 2026, Challenge 2.9 (Waviks). 

**Quick start**
```
pip install -r requirements.txt
python -m pytest -q tests                 # 11 tests, a few seconds
python run_all.py --skip-movies           # thermal model, benchmark, designer, figures (~30 s) -> results_thermal_only.json
```
Open `designer/index.html` in any browser for the interactive pulse designer (single file, works offline). For the movie analysis, download the two movies listed in `movies/SOURCES.md` into `movies/` (needs ffmpeg) and run `python run_all.py` (~2–3 min) -> `results.json`. `results.json` in the repository is the complete run, movies included.

**Question.** Is a 300 µs pulse at the same 9.2 mW worth testing on WSe2/MoSe2, and what would it do?
Data: the Liu et al. paper (*ACS Nano* 15, 8638, 2021), its SI and both movies, and the Waviks starter package.

**The product: the TEM pulse designer** (`designer/index.html`; also served by GitHub Pages if enabled, see below). Pick a substrate, pulse width and power. It shows (linear model, fixed properties):
- the predicted end-of-pulse temperature (hole average or hole centre) with its sensitivity range;
- the fraction of the CW rise reached;
- the power that matches the 10 ms peak;
- the power that matches thermal exposure for a chosen activation energy;
- a heating/cooling trace;
- a four-arm experiment plan with an outcome table, which you can copy as Markdown.

It is one self-contained HTML file (`designer/index.html`, built by `run_all.py` from `designer/template.html` and the solver's exported step responses in `designer/design_data.json`). It needs no Python, no server and no network. `tests/test_designer_js.py` runs the page's JavaScript in Node.js and checks it against the Python solver: end-of-pulse temperatures within 1 K, matched-peak and matched-exposure powers within 0.1 and 0.2 mW (they agree to 0.01 mW).

The temperature-dependent SiN result is shown on the page as a separate, conditional table for MoSe2 at the anchor cases. It is not applied to the interactive numbers, because a single scale factor cannot represent a nonlinear model.

**Evidence labels used below:**
- **SOURCE**: reported in the SI or starter package.
- **MEASURED**: extracted by us from the movies.
- **CALIBRATED**: fitted to the CW reference.
- **DERIVED**: model result that does not depend on the calibration factor.
- **PREDICTED**: absolute model output that rests on the calibration.
- **HYPOTHESIS**: conditional on an assumed mechanism.
- **BENCHMARK**: comparison with published time-resolved thermal data from a different setup.

Every temperature says whether it is the **hole centre** or the **hole area-average**. Unlabelled temperatures are hole area-average.

## Answer in four lines

1. **DERIVED.** At the same power, a 300 µs pulse reaches **0.57 (0.54–0.60)** of the CW temperature rise, and a 10 ms pulse reaches **0.90 (0.88–0.92)**. Paired under identical assumptions, the 300 µs rise is **0.61–0.66×** the 10 ms rise.
   - These numbers do not depend on laser power, absorptance or the calibration factor.
   - They do depend on geometry, the thermal properties, the source profile, and the assumption that properties are fixed (a linear model).
   - With measured temperature-dependent SiN properties, the ratio moves to 0.67–0.68 (see "77 K → 298 K transfer").
2. **PREDICTED.** For WSe2/MoSe2 at 9.2 mW, the end of a 10 ms pulse is about 555 K and the end of a 300 µs pulse about 461 K (hole average), a drop of 64–132 K. If the transformation is thermally activated (Arrhenius, Ea = 0.5–2.5 eV), the same-power 300 µs pulse delivers only **4×10⁻³ down to 1.3×10⁻⁶** of the 10 ms exposure (**HYPOTHESIS**).
3. **MEASURED + PREDICTED.** In Movie S2, the aligned-lattice contrast first rises above its low-power control band at **8.6 mW**, in every ROI and registration variant we tried. The model places that at about 538 K. A 300 µs pulse at 9.2 mW is predicted to stay roughly 75 K below it.
4. **Recommendation.** Test 300 µs as one arm of a four-arm experiment that separates "peak temperature matters" from "time at temperature matters": fresh-area reference (R), same power (A), matched peak (B), matched exposure (C). Same-power 300 µs on its own is predicted to show little change.

## Run it

```
pip install numpy scipy matplotlib pillow pytest     # plus ffmpeg on PATH for the movie steps
python -m pytest -q tests                            # numerical verification, a few seconds
python run_all.py                                    # everything, about 2-3 min -> figures/, results.json, designer
python run_all.py --skip-movies                      # no movies needed -> results_thermal_only.json (results.json untouched)
python run_all.py --power 14.5 --pulse 300e-6 --substrate MoSe2   # any custom case, about 1 s
```

You can also open `pulse_width_tem.ipynb` and use Run All. Power, pulse width and substrate are set in its first cell. All assumptions are in `ASSUMPTIONS` in `laserheat.py`.

To view the designer locally, run `cd designer && python -m http.server`, then open http://localhost:8000.

## Model

- **One temperature (the brief's model, M0)** for the film over the hole at the beam centre: C dΔT/dt = f·A·η·P(t) − G·ΔT.
  - η = 0.149 is the fraction of the elliptical Gaussian beam (1/e² radii 5.2 × 3.7 µm, **SOURCE**) that falls on the 1.25 µm-radius hole.
- **Radial finite-volume model (M1).**
  - The suspended film over the central hole sits inside a 200 nm SiNx membrane carrying the same film. The membrane's hole lattice is treated as an effective medium (24 % porosity).
  - A Gaussian source heats it. The Si frame is held at 298 K at the 0.5 mm window edge.
  - M0 takes its G from M1's steady state, and its C from a single-exponential fit to M1's 10 ms heating curve (τ ≈ 240 µs).
- **Why both models are needed.**
  - The film over the hole equilibrates in nanoseconds, but the SiNx around it keeps warming *logarithmically* for milliseconds.
  - No single τ fits both 300 µs and 10 ms, so M0 overstates the 300 µs fraction (0.71 vs 0.57).
  - The benchmark below supports M1 over a single exponential on real data.

### Calibration: what it can and cannot tell us

- With nominal power, 6 % absorptance and textbook SiNx, M1 gives **129 K/mW** for bare MoSe2. The **SOURCE** value from Note S1 / Fig. S10 is **17 K/mW**.
- Raising SiNx conductivity can't close the gap: it would need to be about 40 times textbook. So we fit one delivered-power factor, **f = 0.132** (**CALIBRATED**).
- **Identifiability.** One CW slope fixes only the product f·A_MoSe2 (≈ 0.0079), together with the assumed thermal conductances. f and A cannot be separated, so we claim neither.
  - Predictions for other films depend on the *ratio* A_sample / A_MoSe2.
  - The normalized results in line 1 depend on neither.
- **Candidate explanations for f** (not resolved):
  - optical loss before the specimen plane (the metadata's `specimen_plane_pulse_power_mW` is empty);
  - lower real absorptance (785 nm sits on the MoSe2 A exciton, so absorptance shifts with temperature);
  - the EELS observable is not the hole mean (we carry "hole mean" and "hole centre" as calibration scenarios);
  - extra conduction paths.
- **Alternative analysis of the same S10 data** (not independent evidence).
  - Converting the digitized exciton-A peaks with O'Donnell–Chen (S = 1.93, ⟨ħω⟩ = 15 meV) gives 18.6 ± 0.6 K/mW, and reproduces the −0.33 meV/K slope of the S10b axis.
  - We use 19.2 K/mW as the high end of the slope range.

### 77 K → 298 K transfer (tested)

The CW reference used a 77 K cryo mount, but the movies used a room-temperature holder. The SI, like our v2, assumes ΔT per mW carries over.

We tested that with measured SiN thermal conductivity and heat capacity versus temperature (Ftouni et al., *PRB* 92, 125439, 2015). The values were read from their figures. Their data are for 50 and 100 nm membranes between 10 and 300 K, not our 200 nm grid at 400–550 K. Above 300 K we used two extrapolations, "flat" and "rising". This is a scenario, not a validated correction or a rigorous bound.

| | constant properties (v2) | k(T), c(T), "flat" | k(T), c(T), "rising" |
|---|---|---|---|
| f, calibrated at a 77 K mount | 0.132 | 0.099 | 0.099 |
| CW slope at a 298 K mount | 17 K/mW (assumed) | 12.9 K/mW | 12.6 K/mW |
| MoSe2, 10 ms, 9.2 mW | 555 K | 458 K | 451 K |
| MoSe2, 300 µs, 9.2 mW | 461 K | 405 K | 402 K |
| paired ratio 300 µs / 10 ms | 0.63 | 0.668 | 0.680 |
| matched-peak power at 300 µs | 14.5 mW | 13.8 mW | 13.7 mW |

**Reading.**
- If amorphous SiN behaves like the Ftouni films, the CW slope at a room-temperature mount is 24–26 % lower than 17 K/mW, and the pulse rises above 298 K are lower still: 38–41 % at 10 ms and 34–36 % at 300 µs.
- The matched-peak power barely moves, and the 300 µs/10 ms ratio moves only from 0.63 to 0.67–0.68.
- So the *recommendation* survives the transfer. The *absolute temperatures* carry this extra, one-sided uncertainty.
- The designer shows this as a separate table and does not apply it to the interactive numbers: a single scale factor cannot represent a nonlinear model.

## Results: 9.2 mW single pulse, starting at 298 K

| case | M1 radial (hole average) | M0 one-T | end-of-pulse range (both models) | hole centre − edge |
|---|---|---|---|---|
| S1 WSe2/graphene, 10 ms | 389 K | 394 K | 334–512 K | 3 K (1–14) |
| S2 WSe2/MoSe2, 10 ms | 555 K | 584 K | 471–706 K | 60 K (25–122) |
| S2 WSe2/MoSe2, 300 µs | 461 K | 501 K | 404–647 K | 60 K (25–122) |

**How the ranges are built.** Each is the min/max over 64 recalibrated scenarios, with both models evaluated in each. The scenarios vary:
- MoSe2 absorptance, 5–7 %;
- precursor absorptance, 4–6 %;
- CW slope, 16–19.2 K/mW;
- k(SiNx), 2.5–3.5 W/m/K;
- substrate k: MoSe2 30–60, graphene 400–2000 W/m/K;
- calibration observable: hole mean or hole centre.

These are **sensitivity envelopes, not confidence intervals**, and they exclude the 77 K transfer correction above. The designer shows the M1-only envelope (for example 404–544 K for 300 µs on MoSe2), because the benchmark favours M1.

**Why the marginal ranges overlap, and why that doesn't matter.** Absorbed power shifts both pulse widths together. Use the paired ratio to compare them.

**Cooling and repetition.** After the pulse, the film is back within 1 K of 298 K in about:
- 40 ms on MoSe2 after a 10 ms pulse;
- 8 ms on MoSe2 after a 300 µs pulse;
- 20 ms on graphene.

At 0.5 Hz there is no build-up from pulse to pulse.

**Figures.**
- `figures/heating_curves.png`: heating and cooling.
- `figures/normalized_response.png`.
- `figures/power_width_map_MoSe2.png`: power–width map with the S11 hot-stage temperatures.
- `figures/center_edge_300us.png`: radial profile.
- `figures/cw_check.png`.

## Benchmark against published time-resolved data (BENCHMARK)

No time-resolved temperature exists for the Liu et al. setup. So we tested the solver on the closest published data: Castioni et al., *Nano Lett.* 25, 1601 (2025) (arXiv:2411.07764), who measured laser-pulse heating and cooling in a (S)TEM by time-resolved EELS thermometry: plasmon shift for the Al film, phonon gain/loss detailed balance for SiNx.
- Curves were digitized from the arXiv figures at 300 dpi (`benchmark/*.csv`).
- Script: `benchmark/benchmark.py`. Figure: `figures/benchmark_castioni2025.png`.

| test | what was fitted | held-out error (RMSE of normalized ΔT) |
|---|---|---|
| SiNx membrane (Fig. 2b), blind, assumed 2 µm FWHM spot | nothing | 22–26 %, biased low |
| SiNx membrane, spot size fitted on 0.2–1 µs (FWHM 3.75 µm) | 1 parameter | **5.7 %** on 1.5–3.8 µs (max 15 %) |
| single exponential fitted on the same 0.2–1 µs window (τ = 1.15 µs) | 1 parameter | 19.5 %, bias −19 % |
| Al film (Fig. 1c), the paper's SI inputs (k = 237, FWHM 2 µm, 35 ns) | nothing | 13 %, bias −12 %: **fails** |

**What this shows.** On real SiNx data, radial conduction with one fitted parameter extrapolates to later times far better than a single time constant does. That is the same physics that drives our 300 µs result.

**Caveats.**
- The spot size and the SiNx diffusivity are degenerate in this test.
- The timescale (µs) is shorter than ours (ms).
- It validates the conduction physics, not our calibration.
- The Al test fails even though our solver passes the analytic plate test. The cause is unresolved (incomplete published inputs, digitization, or a missing loss channel are all possible). We keep it as a negative result.
- The 5.7 % number is an extrapolation test within one trace, conditional on a fitted spot size; it is not a blind validation on a new specimen.

A second candidate was checked and not used: Microscopy & Microanalysis 2026 (arXiv:2602.05911), with 8 nm amorphous carbon and 5 µs pulses at a 50 µs period. It needs radiation and periodic heating, which our model does not include.

## Verification (code correctness, not experimental validation)

`tests/test_verification.py` has 9 tests, and `tests/test_designer_js.py` 2 more; all 11 pass (log: `tests/test_log.txt`):
- zero power stays at 298 K (< 0.01 K);
- M0 matches the analytic square-pulse solution (< 0.5 %);
- Gaussian overlap agrees with brute-force integration (< 0.5 %);
- M1 matches the analytic infinite-plate Gaussian solution, ΔT = P/(4πK)·ln(1 + 8αt/w²) (< 1 %);
- energy balance over heating and cooling (< 1 %);
- linearity in power and CW convergence (< 1 %);
- mesh and time-step refinement changes end-of-pulse temperatures and the ratio by < 2 %, and centre-edge by < 2 K, on both substrates;
- regression of the CW re-fit;
- the designer's JavaScript reproduces the Python end-of-pulse temperatures, matched peak, matched exposure (both observables, Ea 0.5–2.5 eV), CW fractions, zero power and equality at the reference width;
- the built designer page is self-contained (no fetch, no remote fonts).

The overlap test caught a real bug: η was 5 % too high (0.157 → 0.149). It cancels in every reported temperature.

## Microscopy: every frame, with controls (MEASURED)

Figures: `figures/movie_traces_all_frames.png` and `figures/movie_regions_9p2mW.png`.

**Method.**
- One frame per pulse; frames 76–80 are at 9.2 mW.
- Controls: frame 0 (pre-pulse) plus frames up to 2.6 mW. Treating those low-power frames as unchanged is an assumption.
- An onset is the first power where the proxy exceeds control mean + 3σ for three consecutive frames.

**Scale.** The bar scale is treated as a **provisional internal calibration**. Taking MoSe2 {100} = 0.285 nm as the internal standard, the bar reads about 11 % small. Distances below are bar-scale values.

- **S2 (MoSe2).**
  - The sharp hexagonal ~0.256 nm (bar scale) lattice is **already present in frame 0**, so it is the MoSe2 substrate (v1 was wrong about this).
  - We tested and rejected a 40° specimen-tilt explanation for the 0.256 vs 0.285 nm offset. Tilt would spread the three spot directions between 0.22 and 0.28 nm, but all three sit at 0.25–0.26 nm.
  - The aligned-spot signal passes its control band at **8.6 mW**. This signal is substrate plus any epitaxial WSe2; the proxy cannot tell them apart.
  - At 9.2 mW it is 1.75× control. It grows strongly at 11–16 mW, consistent with SAED epitaxy at 13.5 mW (Fig. S8, **SOURCE**).
  - An off-spot ring that would flag randomly oriented in-plane crystallites is **not detected** at any power. We keep this negative result. SAED in Fig. S8 does see random orientation at 9.2 mW, over a larger area.
  - In the boxed 9.2 mW region, **aligned-lattice contrast is higher** than in the same box at frame 0, and the amorphous 0.5–0.65 nm signal is weaker. This is consistent with ordering of the overlayer *or* with thinning that exposes more substrate; these images cannot decide.
- **S1 (graphene).**
  - Curved layer fringes appear, with a line-profile spacing of 0.65 nm (bar scale), consistent with WSe2 (002).
  - The coherent-fringe tile fraction passes its control at **8.2 mW**, and an in-plane 0.24–0.30 nm ring at **7.8 mW**.

**Robustness.** We used ROI sizes of 256, 384 and 512 px, each with and without phase-correlation drift registration. Cumulative drift over the movie is 260 px for S1 and 149 px for S2.

| | onset, low-power controls | onset, frame-0-only control |
|---|---|---|
| S2 aligned spots | **8.6 mW in all 6 variants** | 9.2–10.4 mW |
| S1 fringe tiles | 7.5–8.6 mW | 9.2–11.5 mW |

- The S2 onset is stable to ROI and registration.
- Both onsets move up by 1–3 mW if only frame 0 is used as the control, so the absolute onset depends on how the control is defined.
- The ranking of the substrates does not change.

**The two substrates don't agree under a single temperature threshold.** Mapped through the model, the onsets are about **375–379 K on graphene** and **538 K on MoSe2**. Possible explanations, all HYPOTHESES:
- (a) the graphene film absorbs about 3× more, relative to MoSe2, than assumed;
- (b) the two proxies track different processes: layer stacking on graphene, epitaxial alignment on MoSe2;
- (c) the substrate sets the threshold, which is the paper's own theme;
- (d) electron-beam effects.

The movies carry the whole power-staircase history, so these are cumulative-history onsets.

## Recommendation

**Run four pulsed arms and one laser-off control, five pulses each.** Put each arm on its own fresh MoSe2 area, randomize the arm order, replicate areas if possible, and keep the delay, imaging dose and analysis the same. Predefine the structural observable and corroborate it with SAED or another phase-sensitive measurement.

| arm | pulse | predicted end of pulse (hole average) | what it tests |
|---|---|---|---|
| **R** | 10 ms at 9.2 mW | 555 K (471–706) | fresh-area reference: the published setting without the preceding power staircase |
| **D0** | laser off, same electron dose and imaging sequence | 298 K | beam-only control |
| **A** | 300 µs at 9.2 mW | 461 K (404–647) | same power, shorter pulse: is the change smaller, as predicted? |
| **B** | 300 µs at **14.5 mW** (hole average) / **13.7 mW** (hole centre) | same as R | supports or weakens peak temperature as the controlling variable |
| **C** | 300 µs at **~16–31 mW** (Ea 2.5 → 0.5 eV; ~20–21 mW at Ea ≈ 1 eV) | ~580–850 K | supports or weakens matched Arrhenius exposure (HYPOTHESIS): time at temperature |

**How arm C's power is set.**
- Matched exposure uses the area-averaged local Arrhenius rate over the hole, D = ∫[⟨exp(−Ea/kT(r,t))⟩ − exp(−Ea/kT₀)] dt, not the rate at the mean temperature. With the hole-centre rate instead, the powers are 0.3–1.4 mW lower. The designer uses the same definition and matches the Python values to 0.01 mW.
- It does not depend on whether we integrate for 20 or 60 ms.
- Fig. S4 (**SOURCE**) reports a single 300 µs pulse at 28 mW giving films like sequential processing. That lies inside arm C's band, but one point does not discriminate.

**Before running.** Arm B and C powers are model outputs, not instrument settings or operating permission. Confirm power limits, duty cycle and damage thresholds with the instrument owner. The designer has no default limit: it checks feasibility only after you enter an owner-confirmed maximum, and it reports when no matched-exposure power exists inside the model's 0–60 mW domain.

### How to read the outcome

Structural outcomes support or weaken a hypothesis about what controls the change, under the stated assumptions. A matched outcome is not proof of mechanism, and no structural outcome tests the temperature prediction itself.

| observed, compared with R | supports | also consistent with |
|---|---|---|
| D0 (laser off) changes like R | beam-induced change: heat is not required | cumulative electron dose; contamination |
| A changes as much as R, D0 unchanged | weakens "the shorter pulse is too cool to transform"; does not by itself test the temperature prediction | saturated response; substrate templating that needs little heat; the pulse is hotter than modelled (check with time-resolved EELS) |
| A unchanged, B matches R | peak temperature as the controlling variable | saturated response in B; a structural proxy blind to slower kinetics |
| A and B unchanged, C matches R | time at temperature (thermally activated, Ea near the chosen value) | wrong peak prediction at 300 µs, offset by C's higher power |
| B and C both match R | **inconclusive** between peak and exposure: the response saturates | repeat with a lower reference power so R itself is unsaturated |
| R does not transform, or differs from the published block | **non-discriminating run**: history dependence or a different specimen | preceding power staircase; film thickness or contamination on the fresh area |
| signals too noisy to rank | **inconclusive** | needs SAED or another phase-sensitive observable alongside imaging |

### The thermal prediction is tested separately

- **Thermal test.** Measure the time-gated EELS exciton-A temperature on bare MoSe2 at the end of the pulse, at **several widths** (for example 100 µs, 300 µs, 1 ms, 10 ms), stating whether it is the hole centre or an average.
  - The linear model predicts end-of-pulse rise / CW rise of 0.54–0.60 at 300 µs and 0.88–0.92 at 10 ms (0.67–0.68 for the 300 µs / 10 ms ratio in the temperature-dependent SiN scenario, vs 0.63).
  - A reading outside this range (for example near 1.0 at 300 µs) rejects the predicted response under the tested conditions. Several causes could explain it (support conduction, absorptance changes, beam profile, wrong parameters), so it would not identify one; the arms would then be redesigned with the designer, not dropped.
- **Structural outcomes** (table above) test which thermal variable controls the change, conditional on the temperatures; they cannot falsify the temperatures.

### What each measurement would constrain

| measurement | constrains |
|---|---|
| end-of-pulse EELS T at several widths | the normalized response curve: SiNx diffusivity, support geometry, M0 vs M1 |
| CW EELS slope at a room-temperature mount | the 77 K → 298 K transfer (expected ~12.6–12.9 K/mW if the Ftouni k(T) applies) |
| specimen-plane power meter reading | the optical-loss part of f; absolute temperatures still need the absorptance, which a power reading alone does not give |
| spot size at the specimen | η and the hole centre − edge difference |
| arms R/A/B/C structural outcome | which thermal variable (peak or exposure) controls crystallization |

### Spot-radius stress test

Both beam radii scaled together (aspect kept), f recalibrated for each, MoSe2 at 9.2 mW, hole average. This is a **stress test**, not a measured beam uncertainty or a probability interval, and it is kept separate from the 64-scenario envelope. It was suggested by an independent reviewer, whose numbers we reproduce exactly (`results_thermal_only.json` / `results.json`, key `spot_radius_stress`).

| radius × | 300 µs | 10 ms | rise ratio | matched peak | centre − hole edge at 300 µs |
|---|---|---|---|---|---|
| 0.8 | 470.7 K | 557.0 K | 0.667 | 13.80 mW | 84 K |
| 0.9 | 465.3 K | 555.8 K | 0.649 | 14.17 mW | 71 K |
| 1.0 | 460.7 K | 554.8 K | 0.633 | 14.52 mW | 60 K |
| 1.1 | 456.5 K | 553.9 K | 0.619 | 14.85 mW | 52 K |
| 1.2 | 452.7 K | 553.0 K | 0.607 | 15.17 mW | 45 K |

The shorter pulse stays cooler at equal power in every case (ratio 0.607–0.667) and the matched peak moves only 13.8–15.2 mW. The centre-to-edge gradient (45–84 K) is much more sensitive, so the specimen-plane spot size should be measured before any spatial recommendation. A source-profile or beam-offset study was not done.

### Stretch goal: centre-to-edge

- At the end of 300 µs on WSe2/MoSe2, the hole centre is **60 K** (25–122 K) hotter than the hole edge, and about 94 K hotter than the beam's 1/e² radius.
- The film sets this gradient in nanoseconds, so it is the same at 10 ms.
- On graphene it is 3 K.
- It doesn't change the recommendation, but it means **image the hole centre**: a hole average under-reports the hottest point by about 30 K.

## Relation to prior work

This is not the first thermal model of laser heating in a TEM.
- Liu et al. (2021) give the CW EELS calibration and the pulse data we use.
- In-situ laser heating in TEM is an established technique with its own photothermal modelling literature.
- Castioni et al. (2025) and the 2026 STEM platform paper (arXiv:2602.05911) measure time-resolved laser heating directly.

What this submission adds is narrow:
- a calibrated, verified and benchmarked pulse-width model for this specific holey-SiNx geometry;
- an explicit statement of what one CW slope can and cannot identify;
- a four-arm experiment with a laser-off control, whose outcomes are stated as conditional support, with the thermal test kept separate;
- a tool that turns those into a pulse plan.

## Revision history

- **v1**: one-temperature and radial models, calibration, movie regions, recommendation.
- **v2**: identifiability of f×A, normalized response as the headline, verification tests, all-frame movie traces with controls (the S2 lattice turned out to be the pre-existing substrate).
- **v3**: Castioni 2025 benchmark, temperature-dependent SiN scenario, centre vs average matching, movie robustness, the interactive designer, fresh-area reference arm and outcome table.
- **v3.1**: designer brought into exact agreement with the Python solver (area-averaged local exposure, golden tests), scalar temperature correction removed, laser-off dose control, structural outcomes no longer claimed to test temperatures, benchmark described correctly as EELS thermometry.
- **v3.2 (this release)**: spot-radius stress test, A/B/C plan restricted to widths below about 3.3 ms, thermal-only runs write a separate results file.

External reviews were used during development; every claim was checked against the code before a change was made. Negative results (Al benchmark, off-spot ring) are kept.

## Limitations

- The main model uses constant, temperature-independent properties. The k(T) test bounds the effect for SiN only.
- Radiation is neglected (about 10⁻⁵ of absorbed power at these temperatures).
- The beam is treated as axisymmetric, using the geometric-mean radius. The elliptical overlap differs by 0.5 %.
- Absorptances simply add, and the absorptance of the crystallizing film is held fixed.
- Only the central hole is resolved explicitly.
- The benchmark is on a different setup and timescale, with a degenerate spot size.
- The structural proxies are FFT-based, not phase fractions.
- Adjacent frames are not independent samples, and the onsets are cumulative-history onsets.

## Hosting the designer (optional)

In the GitHub repository, Settings → Pages → Deploy from branch `main`, folder `/ (root)`. The designer is then at `https://<user>.github.io/<repo>/designer/`.

## License and data

Code: MIT (see `LICENSE`). Data in `data/` come from the Waviks challenge starter package and Liu et al. (*ACS Nano* 2021) SI; digitized benchmark curves in `benchmark/` are derived from Castioni et al. (*Nano Lett.* 2025, arXiv:2411.07764); all remain under their original terms and are included for reproducibility with citation. The movies are not redistributed: see `movies/SOURCES.md`.

## Files

| file | contents |
|---|---|
| `laserheat.py` | models (M0, M1, temperature-dependent M1), beam overlap, CW calibration and re-fit |
| `run_all.py` | cases, 64-scenario grid, paired ratio, normalized response, pulse map, matched peak and exposure, 77 K transfer, designer export, figures |
| `movie_regions.py` | 9.2 mW region annotation, all-frame traces, robustness |
| `benchmark/` | Castioni 2025 digitized curves and the comparison script |
| `designer/` | the pulse designer: `index.html` (self-contained, built), `template.html` (source), `design_data.json` (solver export) |
| `tests/` | numerical verification |
| `pulse_width_tem.ipynb` | Run All notebook with outputs |
| `results.json` | every number quoted here (complete run, movies included) |
| `data/` | starter-package CSVs, unchanged |
| `movies/` | figshare Movies S1 and S2 (MD5 checked; not in the code zip) |

**Sources.**
- Data and movies: Liu et al. (*ACS Nano* 2021) via ACS figshare, and the Waviks starter package.
- Benchmark curves: digitized from Castioni et al. (*Nano Lett.* 2025, arXiv:2411.07764).
- SiN properties: Ftouni et al. (*PRB* 2015).

Code was written for this submission.

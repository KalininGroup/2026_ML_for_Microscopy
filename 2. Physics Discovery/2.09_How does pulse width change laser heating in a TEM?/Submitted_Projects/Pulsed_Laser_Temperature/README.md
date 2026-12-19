# How does pulse width change laser heating in a TEM?

MIC Hackathon 3, challenge 2.9 (Waviks), by Sakibul Islam Sazzad.

We model laser heating of amorphous WSeₓ on suspended graphene and on suspended MoSe₂ (785 nm, 9.2 mW). From the model and the published movies, we decide whether a 300 µs pulse is worth testing on MoSe₂.

## Answer

**Yes, test it, but at about 12–13 mW, not at 9.2 mW.**

- **The temperature ratio is robust.** At the same 9.2 mW, a 300 µs pulse gives **0.74×** the 10 ms temperature rise on MoSe₂ (Monte Carlo 0.65–0.79). This holds under every calibration and material assumption we tried.
- **Matching takes about 12.4 mW.** Reaching the 10 ms end-of-pulse temperature needs ≈ **12.4 mW** (11.6–14.2 mW).
- **At matched temperature, heating is far more confined.** Each pulse deposits **3.7 µJ instead of 92 µJ**. The SiNx membrane 10 µm away rises **~45 % less**.
- **The reason is two heating timescales.** The suspended hole heats in under a microsecond. The SiNx membrane keeps heating slowly, roughly logarithmically, for milliseconds. A 300 µs pulse cuts most of that slow tail.
- **A one-temperature model misses this.** Its time constant is 0.2–18 µs, so it reaches steady state long before 300 µs and predicts no pulse-width effect. The C and G it fits are reported below anyway.

**Proposed experiment.** Run a 300 µs power ladder on MoSe₂ from 9.2 to 14 mW, keeping the published 5 pulses per step. Compare the crystallisation onset power with the 10 ms series.
- If crystallisation is set by the end-of-pulse temperature, the onset should shift up by ≈ 1/0.74 ≈ 1.35×.
- A larger shift would mean time-at-temperature, or kinetics, controls crystallisation.

**A measurement that could change this.** Measure the temperature during the pulse, for example with EELS gated at 0.3 ms and 10 ms on precursor-covered MoSe₂.
- If ΔT(0.3 ms)/ΔT(10 ms) is close to 1, the grid sinks heat much better than a free SiNx membrane. A 300 µs pulse could then be tested at the same 9.2 mW, with no confinement gain.
- The 785 nm absorptance of the WSeₓ/MoSe₂ stack at 298 K would decide between H1 and H2 (below). That would fix the absolute temperatures.

## End-of-pulse temperatures at 9.2 mW

Values are hole-averaged temperatures (start 298 K), given as nominal [5–95 %].

| Case | H1: all absorption scaled by η | H2: shortfall only in bare MoSe₂ |
|---|---|---|
| S1 graphene, 10 ms | 377 K [347–405] | 838 K [694–993] |
| S2 MoSe₂, 10 ms | 541 K [476–571] | 1188 K [901–1415] |
| S2 MoSe₂, 300 µs | 478 K [421–495] | 960 K [697–1147] |

**Why the ranges are wide.** The dominant uncertainty is how much power is absorbed.

- **The CW check.** Converting the Fig. S10 EELS A-exciton shifts to temperature with the O'Donnell law gives **15.3 K/mW** (11–17 K/mW depending on the exciton temperature coefficient). The published value is ~17 K/mW. With the metadata absorptance (5–7 %) and literature conductivities, the geometry alone predicts ~106 K/mW.
- **The calibration factor η.** To match the CW data, only **η ≈ 0.15** (0.10–0.22) of the nominal absorbed power can be heating the film. We fit η to the CW data, and that fit is stated here.
- **Two hypotheses.**
  - **H1:** η applies to every absorber. Graphene would then be only ~380 K at its observed crystallisation onset, which is too cool to crystallise WSeₓ in milliseconds.
  - **H2:** η applies only to bare MoSe₂ at 77 K, for example because the A exciton detunes from 785 nm. This makes graphene ~900 K at onset, which is plausible. However, MoSe₂ at the higher powers in Movie S2 would then exceed ~1500 K.
  - The truth lies between H1 and H2. The pulse-width ratio and the recommendation hold under both.
- **Other effects on the range:**
  - **Spot size:** reading the reported 5.2 × 3.7 µm spot as FWHM rather than 1/e² lowers the absorbed fraction in the hole.
  - **SiNx properties:** a higher SiNx κ or a smaller sink radius lowers all temperatures, and mostly the slow 10 ms tail.

**Checks**
- **Zero power:** the film stays at 298 K to machine precision.
- **CW check:** the calibrated model reproduces 15.3 K/mW (range 11.3–17) by construction. Fitted values: η; nominal κ_MoSe₂ = 65 W/m/K, κ_SiN = 3 W/m/K, sink radius 250 µm.

**One-temperature model, C dΔT/dt = P_abs − GΔT, fitted to the radial model (nominal; the same under H1 and H2).**
- MoSe₂: G ≈ 0.4–0.6 µW/K and τ = C/G ≈ 0.2–0.8 µs.
- Graphene: G ≈ 0.8 µW/K and τ ≈ 18 µs.
- Both time constants are far shorter than 300 µs, so a single temperature misses the membrane tail. That is why it predicts no pulse-width effect.

**Stretch goal: center-to-edge difference.** At the end of the 300 µs pulse, the hole center is **151 K (H1) to 554 K (H2) hotter than the hole edge** on MoSe₂. Graphene shows 10–68 K. This gradient sets up within microseconds, so it is identical at 10 ms. It does not change the pulse-width recommendation. It does mean crystallisation should start near the hole center, so images should be taken there. "The temperature" of the region is a hole average.

## How the assumptions drive the ranges

![sensitivity](fig/f06_sensitivity.png)

The Spearman rank correlations over 300 Monte Carlo draws are plotted in `fig/f06_sensitivity.png`.

- **Absolute temperatures.** These are set by the **absorbed-power assumption**: H1 vs H2 gives |ρ| ≈ 0.85–0.9 for every case. Heat loss comes second, through κ_graphene for graphene, and through κ_MoSe₂ and the sink radius for MoSe₂.
- **The 300 µs / 10 ms ratio.** This is set only by the **beam size and the heat-loss path**: spot = FWHM vs 1/e² gives ρ = −0.86, κ_MoSe₂ gives −0.47 and κ_SiN gives +0.22. Absorbed power, H1 vs H2 and the CW calibration do not matter for it. So the recommendation does not depend on the most uncertain input, and a measured beam profile would tighten it most.
- **Why the MoSe₂ ranges overlap.** The 10 ms and 300 µs ranges overlap, for example 476–571 K vs 421–495 K under H1, because both share the same uncertain inputs. Within any single draw, the 300 µs pulse is cooler in **100 % of 300 draws**, by **51–265 K** (median 88 K). The ratio is 0.65–0.78 (median 0.71).
- **Movie-constrained check.** We force MoSe₂ to heat like graphene per mW, as the equal onsets imply, in two ways.
    - Scaling MoSe₂'s absorbed power by 0.63 leaves the ratio at **0.74**.
    - Raising κ_MoSe₂ to an implausible ≈ 460 W/m/K gives a ratio of **0.68**. The matched power is then 13.5 mW and the center-to-edge difference falls to ≈ 90 K.
    - Either way, the 9.2–14 mW ladder brackets the matched power.

## Movies

**FFT crystallinity index.** For each frame we take the peak-to-median ratio of FFT power in the 0.25–0.32 nm (in-plane WSe₂) and 0.60–0.78 nm (layer) bands. Each movie uses its own burned-in scale bar (168 px = 5 nm in S1 and 10 nm in S2).

| Movie | In-plane lattice onset | Behaviour above onset |
|---|---|---|
| S1 graphene | ~10.4 mW | peaks near 16 mW |
| S2 MoSe₂ | ~10.0 mW | rises more gradually, strong from 10–15 mW |

**Same-threshold test.** If WSeₓ crystallises at the same temperature on both substrates, nearly equal onset powers mean nearly equal heating per mW. The model instead predicts MoSe₂ heats 1.65× (H2) to 3.1× (H1) more than graphene, so it overheats MoSe₂ relative to graphene. The likely causes are a higher MoSe₂ conductivity or lower precursor absorption on MoSe₂.

**Movie-consistent estimate.** Graphene's onset temperature (≈ 910 K under H2) implies **MoSe₂ ≈ 860 K at 9.2 mW, 10 ms, and ≈ 715 K at 300 µs**. Epitaxial templating would only lower MoSe₂'s threshold, so these are upper bounds. The pulse-width ratio (0.74) does not depend on this.

**Annotated regions (frame 78, 9.2 mW).** Fringe spacings are read on Bragg-filtered images.
- **S1 graphene:** edge-on layered stacks with spacings of **0.71–0.74 nm** (FFT **0.76 nm**). This is local layered order, as in the worked example (~0.7 nm).
- **S2 MoSe₂:** in-plane lattice fringes at **0.26 nm** (FFT 0.262 nm). This is the {100} spacing of WSe₂/MoSe₂ (0.28 nm), about 8 % low, which is within the scale-bar calibration. Crystalline WSe₂ registered to the substrate is already present at 9.2 mW.

## Video

[Narrated walkthrough](video/mic3_c29_laser_heating_video.mp4) (1:56). Frames come from `scripts/v01_frames.py`. The voiceover is synthetic (Kokoro TTS, `scripts/v02_narrate.py`).

## Run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute laser_heating_tem.ipynb     # ~1 min, CPU only
```

Or run `scripts/s01…s05` in order from the repository root.

The scripts are flat (no functions). Power, pulse widths and all physical ranges are variables at the top of `scripts/s02_heat_model.py`.

## Timeline (disclosure)

The challenges were posted on the Miro board on Dec 14, 2026; the hackathon officially launched Dec 15, 10:00 AM EST.
Work on this entry started after the challenge was posted and before the official launch:

* **Before launch (Dec 15, 1:02 – 1:15 AM EST):** two-timescale heat model, end-of-pulse temperatures, CW calibration, Movie S1/S2 analysis and first video (commits `e0f87b5`, `3a157a1`).
* **After launch (Dec 15, 12:22 PM EST onward):** sensitivity ranking, paired-overlap analysis, movie-constrained checks, updated video and write-up (commit `f8283b7` and later).

No work on this problem predates the challenge release. The full commit history is public.

## Data

- **`data/*.csv`:** the verified starter package by Ben Wolf (Waviks): exposure metadata, digitised Fig. S5 pulse schedule, Fig. S10 CW EELS peaks, and the frame-to-power map.
- **Movies:** Movies S1 and S2 from Liu et al., *ACS Nano* **15**, 8638–8652 (2021), [doi:10.1021/acsnano.1c00571](https://doi.org/10.1021/acsnano.1c00571), licensed CC BY-NC 4.0. Download `nn1c00571_si_002.mp4` and `nn1c00571_si_003.mp4` from the [ACS figshare collection](https://acs.figshare.com/collections/Understanding_Substrate-Guided_Assembly_in_van_der_Waals_Epitaxy_by_i_in_Situ_i_Laser_Crystallization_within_a_Transmission_Electron_Microscope/5409492) into `data/`. They are not redistributed here.

## Assumptions and limits

- **Geometry:** axisymmetric, one hole, and neighbouring holes ignored. The SiNx membrane is a disk with an isothermal edge at 200–300 µm.
- **Material properties:** constant (temperature-independent) properties. The precursor is a thin conductor that absorbs but conducts little.
- **Absorption:** set by the metadata absorptance times the CW-calibrated factor η. Beam heating of the electron-transparent film is ignored.
- **Crystallisation index:** a contrast-based proxy, sensitive to focus and drift. The onset powers carry roughly one power step (~0.4 mW) of uncertainty.

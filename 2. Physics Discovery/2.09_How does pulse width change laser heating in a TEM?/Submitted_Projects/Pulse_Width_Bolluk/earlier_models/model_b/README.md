# Pulse width and laser heating in a TEM (Waviks Vesta, problem 2.9)

Heat-transfer model of laser-heated a-WSe_x on graphene and MoSe2, built from the starter package and Liu et al., ACS Nano 15, 8638 (2021).
It answers: is a 300 us pulse worth testing on MoSe2 instead of the published 10 ms pulse at the same 9.2 mW?

**Answer.** Yes. A one-temperature model (the form the challenge specifies) says both pulses end at the same temperature (585 K), because the film heats in about 35 ns.
Adding the SiNx membrane (axisymmetric finite-element model) changes that: the hole keeps warming through the pulse, and the 300 us pulse ends about 70 K cooler
(487 K vs 562 K, hole mean; paired difference 31-113 K in every Monte Carlo draw). So 300 us works as a temperature knob. Follow-up and the measurement that could change it are in the summary.

## Quick start
Python 3.9+ with `numpy`, `scipy`, `matplotlib`, `pillow` (see `requirements.txt`). Optional: `ffmpeg` and the two published movies for the movie panel; `nbformat`, `nbconvert`, `ipykernel` for the notebook.

    pip install -r requirements.txt
    python run_all.py              # ONE COMMAND, about 1-2 minutes; writes everything to outputs/
    python run_all.py --quick      # same, skipping the interface-conductance sweep

or open `pulse_heating.ipynb` and **Run All** (about 2 minutes; the first code cell holds the settings).
`run_all.py` prints the headline numbers at the end.

## Change power, pulse width, substrate
- Command line, one-temperature model: `python pulse_heating.py --power 12 --pulse-ms 0.5 --substrate MoSe2`
- Command line, one-temperature model and membrane FEM with ranges: `python fem_study.py --power 12 --pulse-ms 0.5 --substrate MoSe2`
- Notebook: edit `POWER_MW`, `PULSE_MS`, `SUBSTRATE` in the first code cell, then Run All.
- The three required cases are listed in `pulse_heating.CASES`. Beam width: `python run_all.py --beam-scale 1.8` (see Details).

## Values used
One-temperature model: C dT/dt = P_abs(t) - G (T - 298 K), square pulse.
- Fitted (one value): G(MoSe2) = 0.527 uW/K, chosen so bare suspended MoSe2 rises 17 K/mW (published, 77 K mount).
- Absorbed power: f_beam x P x (A_substrate + A_precursor); f_beam = 0.149 (5.2 x 3.7 um Gaussian, read as 1/e^2 radii, on the 2.5 um hole); A = 6 % MoSe2, 2.3 % graphene, 5 % precursor.
- Assumed: G(graphene) = 30 x G(MoSe2) (range 3-140); C only sets the ns rise time.
- Ranges: Monte Carlo over absorptances, calibration slope (15-19 K/mW), C and the graphene ratio. Movie temperatures are predictions.
Membrane FEM: one absorbed-power scale (0.07-0.47) absorbs the gap between literature values and 17 K/mW; details below.

## Results at 9.2 mW (end of pulse, 5-95 % range)
| Case | One-temperature model | Membrane FEM, hole mean |
| --- | --- | --- |
| S1 graphene, 10 ms | 304 K (300-351) | 357 K (314-432) |
| S2 MoSe2, 10 ms | 585 K (526-653) | 562 K (505-627) |
| S2 MoSe2, 300 us | 585 K (526-653) | 487 K (432-567) |

Checks: zero power stays at 298 K (largest deviation 0.0 K). CW on bare MoSe2 gives 17.0 K/mW, equal to the published value by construction (it is the calibration);
independent checks are in the summary and in Details.

## Files
- `run_all.py` runs everything below. `pulse_heating.ipynb` is the executed notebook.
- `pulse_heating.py` one-temperature model, ranges, checks, radial model, command line. `make_figures.py`, `movie_regions.py` figures 1-4 and the annotated movie regions.
- `fem_membrane.py`, `fem_study.py` membrane FEM, three cases, ranges, custom case. `make_figures_fem.py` figures 5-6.
- `fem_ladder.py`, `make_figures_ladder.py` power ladder and thermal budget (figures 7-8). `fem_interface.py` interface-conductance sweep (figure 9).
- `make_figures_paired.py` paired difference (figure 10). `fem_calibration.py` which single input is off. `validate_wu2018.py` cross-check against Wu et al. 2018. `diagnose_beam.py` beam width (figure 11).
- `data/` starter CSVs. The published movies (CC BY-NC) are not included: save them in `data/` as `nn1c00571_si_002.mp4` (S1) and `nn1c00571_si_003.mp4` (S2) to regenerate the movie panel; otherwise that step is skipped and the shipped panel is used.
- `outputs/` results (`results.json`, `fem_results.json`, ...) and figures; `outputs_beam1.8x/` the same at 1.8 times the beam radii.

Figures: fig1 heating and cooling (one-temperature), fig2 sensitivity, fig3 CW check, fig4 radial profile, fig5-6 FEM curves and profiles, fig7-8 power ladder and thermal budget,
fig9 interface conductance, fig10 paired difference, fig11 beam width, fig12 heating and cooling curves for the three cases (`make_figures_summary.py`), movie_regions_9p2mW.png annotated movie regions.

## Details: membrane FEM

`fem_membrane.py` is an axisymmetric thin-sheet finite-element model (linear elements in r, graded mesh) of the film
on the 200 nm holey SiNx membrane (hole lattice as an effective medium, frame at 298 K). `fem_study.py` runs it:

    python fem_study.py          # about 10 s; writes outputs/fem_results.json, fig5_fem_curves.png, fig6_fem_profiles.png
    python fem_membrane.py       # self-checks only (analytic disc, decay mode, energy balance)

One amplitude is fitted so bare suspended MoSe2 gives 17 K/mW (hole mean): an absorbed-power scale `eta` (film k = 20 W/mK)
or, for the hole-only configuration, the film's own conductance (needs k = 313 W/mK, outside the literature range).
Ranges are a Monte Carlo over membrane k (1.5-3.5 W/mK), solid ring (0-2 um), window radius, film k (11-40 W/mK),
absorptances, slope, heat capacity and graphene conductance ratio, with both absorption configurations pooled.

## Details: power ladder and thermal budget

    python fem_ladder.py         # about 15 s; writes outputs/fem_ladder.json, fig7_ladder.png, fig8_thermal_budget.png

Scales the membrane FEM (linear in power) to every published staircase power (10 ms), labels each with the published
outcome, and gives the 300 us power that reaches the same end-of-pulse temperature. Also computes the Arrhenius
thermal budget B = integral exp(-Ea/kB T(t)) dt for Ea = 1-3 eV, comparing 300 us and 10 ms pulses and checking the
28 mW / 300 us point (supplement Fig. S4) against the 10 ms dewetting powers.

## Details: interface conductance

    python fem_interface.py      # about 45 s; writes outputs/fem_interface.json and fig9_interface.png

Splits the supported region into two coupled sheets (film, membrane) joined by an interface conductance G_int
(0.2-1000 MW/m2K), mesh refined to 4 nm at the hole edge, and re-runs the 300 us vs 10 ms comparison (60 Monte Carlo
draws per G_int, both absorption configurations). Its self-check confirms that very large G_int reproduces `fem_membrane.py`.

## Details: cross-check against the published Waviks simulation
`validate_wu2018.py` runs the membrane solver on the inputs of Wu et al., Microsc. Microanal. 24, 647 (2018): 20 nm Ag0.5Ni0.5 on 20 nm SiO2,
Beer-Lambert absorption (R = 0.69, 5.52e5 /cm), same 3.7 x 5.2 um beam. Centre temperature rise at 22.2, 12.8 and 36.5 mW (200 us) and 36.5 mW (20 us)
comes out 17-23 % above the published values as stated, and 5-11 % above with the absorbed fraction scaled by 0.9. The radial falloff is steeper than
theirs (centre-to-8 um about 830 K against about 505 K); an independent analytic Green's-function check agrees with this solver, so the difference
belongs to the published model (temperature-dependent conductivity, 3D or sink geometry). Treat the centre-to-edge stretch number as uncertain by up to about 40 %.
Their data are read from the text of the paper, not from their plots.

## Details: paired difference (figure 10)
`make_figures_paired.py` plots the 10 ms and 300 us end-of-pulse temperatures for the same Monte Carlo draw. The marginal ranges overlap
(505-627 K and 432-567 K) but every pair is ordered, 10 ms minus 300 us = 31-113 K (median 68 K).

## Details: note on the CW check
The CW check compares the model with the 17 K/mW slope that the conductance G was fitted to, so the agreement is by construction. It tests the
implementation, not the physics. The independent tests are the zero-power and self-checks, the analytic and mesh-convergence tests of the FEM, and the
Wu et al. cross-check above.

## Details: which single input is off
`fem_calibration.py` holds every input at its literature value except one, solves for the value of that one that gives exactly 17 K/mW,
and reruns the 9.2 mW pulses (hole-only light). The literature values give about 52 K/mW, so absorbed power would have to be 0.32x nominal (0.07-0.47 over the Monte Carlo).
Blaming the monolayer absorptance alone needs 1.9 % (table: 5-7 %); the film conductivity needs 313 W/mK; the beam would need to be 1.8x larger;
no membrane conductivity up to 25,000 W/mK closes the gap. The 300 us / 10 ms temperature-rise ratio stays 0.69-0.84 whichever input is blamed,
but the 10 ms end temperature ranges from 564 K to 825 K, so absolute temperatures need the thermometry measurement.

## Details: beam width, the likely reason for both mismatches
The model does not match the published 17 K/mW (it needs an absorbed-power scale of 0.32), and it does not match the Wu et al. (2018) simulation when run on their inputs
(centre 17-23 % too hot, steeper radial profile). `diagnose_beam.py` scans a beam-width scale s (both radii x s):
- Wu et al.: fitting absorption and film conductivity to their five temperatures gives an rms error of 8.6 % at s = 1, a minimum of 0.4 % at s = 1.8
  (absorption x0.98, conductivity x0.88), and 2.0 % at s = 2.
- Vesta: with light only on the hole, the literature values reproduce 17 K/mW with no fitted scale (scale = 1.00) at s = 1.8.
Both point to the same factor, so the quoted 3.7 x 5.2 um may not be the 1/e^2 radii used here (a 1/e convention would give 1.41, a sigma convention 2.0).
Not settled: with the film absorbing across the whole spot, the Vesta scale stays about 0.13 at any beam width; five numbers read from the paper's text constrain the fit.
`python run_all.py --beam-scale 1.8` reruns everything at s = 1.8 (or set BEAM_SCALE=1.8). At s = 1.8 the hole-only pulse-width result is unchanged
(569 K and 525 K, rise ratio 0.84); with whole-spot absorption the 300 us pulse rises only 0.54 as much as the 10 ms pulse.
Settling it needs the Gaussian definition used in the Waviks simulation or a measured beam profile.

# waviks-pulse-heating

**ML for Microscopy Hackathon 3 · Problem 2.9: How does pulse width change laser heating in a TEM? (Ben Wolf, Waviks, Inc.)**
Team UConn: Meltem Bolluk, Serzat Safaltin, Mehedi Hassan Dipu, Mason Freund (University of Connecticut).
Data: Liu, C., Lin, Y.-C. et al., *ACS Nano* 15, 8638 (2021), and the Waviks starter package.

## Start here (submission)

**Answer.** Yes, a 300 µs pulse at 9.2 mW is worth testing on MoSe₂. Our model says it heats the film 39 % less (35–42) than the published 10 ms pulse. It ends at 448 K (414–480) instead of 543 K (491–593). In our most cautious case it still heats 27 % less (24–28). Graphene at 10 ms ends at 375 K (345–417).

**Why.** The film over the imaged hole settles within about 80 ns. The SiN support carries the same absorbing film and keeps warming for about 10 ms. A 300 µs pulse ends first.

**Run it.** Open `pulse_heating.ipynb` and choose Run All, or use one command:

```bash
pip install -r requirements.txt
python hybrid.py                              # the submitted results, about 1 minute
python hybrid.py --power 12 --pulse-us 500    # any laser power (mW) and pulse width (µs)
```

In the notebook, power and pulse width are in the first code cell. No GPU, network or movie files are needed.

**One fitted number.** Before fitting, the model heats bare MoSe₂ by 130 K/mW. The paper measured 17 K/mW. One factor closes this gap. The reference cannot say whether the film absorbs less or loses heat faster, so both limits are computed: version `base` (less absorbed power, our best estimate) and version `base_heat_loss` (every conductance 7.6 times higher, the cautious limit).

| What the challenge asks for | Where |
|---|---|
| Runnable notebook or script with adjustable power and pulse width | `pulse_heating.ipynb`, `hybrid.py --power --pulse-us` |
| Heating and cooling curves, three cases | `outputs/rep_fig2_curves.png`, `outputs/hybrid_curves.csv` |
| End-of-pulse temperature ranges | `outputs/hybrid_summary.csv`, `outputs/hybrid_pulse_effect.csv` |
| Zero-power and continuous-wave checks, fitted values | `outputs/prof2d_checks.csv`, `outputs/rep_figS1_checks.png` |
| One labelled region per movie at 9.2 mW | `outputs/rep_fig4_movies.png`, `outputs/movie_regions.csv`, `movie_regions.py` |
| Recommendation, and the measurement that could change it | `REPORT_2PAGE.pdf` |
| Stretch goal, centre to edge at 300 µs | `outputs/rep_fig3_profiles.png`, `outputs/centre_edge_range.csv` |
| Tests against published experiments | `hybrid_benchmark.py`, `outputs/hybrid_benchmark.csv` |

Other scripts behind the report (the 2-D runs need scikit-fem and take a few minutes):

```bash
python report_figures.py       # report figures 1, 2 and 4
python profiles_2d.py          # 2-D profiles and checks
python profile_figures.py      # report figures 3 and S1
python movie_regions.py        # report figure 4 and its numbers
python centre_edge_range.py    # range of the centre-to-edge drop
```

Movie frames in `data/frames/` come from the supplementary movies of Liu et al. (CC BY-NC 4.0) and are used for non-commercial research with attribution.

## Earlier development model (not the submitted result)

**Everything below, and `REPORT.md`, `APPENDIX.md`, `CODE_COMPARISON.md` and `development_scenario_model.ipynb`, describes earlier versions. Their temperatures differ from the submitted ones because they spread heat and absorption differently.**

### Quick start

```bash
pip install -r requirements.txt
python run_all.py                    # all checks, 3 cases, scenario ensemble, figures
python run_all.py --power 13.5 --pulse-us 10000 300 50   # other power / pulse widths
```

On Colab, open `development_scenario_model.ipynb`, set `REPO_URL` in the first cell, and choose Run All. The parameter cell has `POWER_mW` and `PULSES_us`.

The full run takes about a minute on a laptop CPU. It needs no GPU, no network and no LLM.

## What it does

- `heatmodel.py` has two models: a radial finite-volume conduction model (suspended 2D layer over a hole, holey SiN membrane, Si frame at 298 K) and the brief's one-temperature model. The beam, geometry and absorptances come from `data/published-exposure-metadata.csv`.
- `run_all.py` does the following:
  - runs the solver checks (zero power, analytic solution, grid and time-step refinement, radiation);
  - calibrates each scenario to the published CW rise of 17 K/mW (`data/figure-s10-cw-mose2-eels.csv`);
  - runs graphene 10 ms, MoSe₂ 10 ms and MoSe₂ 300 µs at 9.2 mW across the scenario ensemble;
  - writes tables and figures to `outputs/`.
- `stages.py` re-runs the model for each film stage seen in the movies (amorphous, crystalline WSe₂, dewetted). It also checks the observed damage thresholds on the two substrates against the model.
- `extra_checks.py` answers review questions: SiN web heating, islands on graphene, Se loss, pulse memory, cooling rate, latent heat.
- `composite.py` replaces summed absorptances with thin-film optics from measured monolayer n, k (`data/optics/`, public domain), shifted with temperature, and reruns the heating as a separate result set.
- `crystallinity.py` measures the film state in every movie frame (lattice-resolved area, break-up flag) and writes `data/crystallinity_per_frame.csv`. It needs the two mp4 files and ffmpeg; the table is committed so nothing else needs them.
- `staged.py` runs the heating model with the film state measured at each power step, solving temperature and temperature-dependent absorption together along the staircase.
- `benchmarks.py` runs the same solver on two published laser-heating experiments on suspended monolayers (Zhang et al. 2015, steady; Dolleman et al. 2018, transient) and on the SiN membrane settling time.
- `hybrid.py` is the hybrid model that combines the best-tested parts of the three team codes, with and without crystallinity (`HYBRID_MODEL.md`).
- `team_benchmark.py` runs our code, Model B's and Model C's on the same benchmarks and the same TEM inputs (`python team_benchmark.py --model-b DIR --model-c FILE`, needs scikit-fem). Results and the comparison of the three codes are in `CODE_COMPARISON.md`.
- `movie_frames.py` measures one region in frames 76–80 of each supplementary movie (9.2 mW): the layer-fringe spacing in S1 and the lattice FFT in S2. The frames are already in `data/frames/`. Re-extracting them from the mp4 files needs ffmpeg.

## Outputs

| File | Content |
|---|---|
| `outputs/case_summary.csv` | End-of-pulse temperature range per case (plausible and all scenarios) |
| `outputs/scenarios.csv` | Every scenario: fitted knob, end-of-pulse temperatures, centre-to-edge drop, cooling time |
| `outputs/pulse_width_effect_MoSe2.csv` | 300 µs against 10 ms, paired within each scenario |
| `outputs/benchmarks.csv` | Solver against published measurements |
| `outputs/checks.csv` | Solver and calibration checks |
| `outputs/movie_frame_predictions.csv` | Predicted temperature range for every movie frame |
| `outputs/movie_measurements.csv` | Fringe and lattice spacings measured in frames 76–80 |
| `outputs/fig1_heating_cooling.png` | Heating and cooling against elapsed time |
| `outputs/fig2_cw_check.png` | CW check: EELS exciton shift and uncalibrated rise |
| `outputs/fig3_end_of_pulse_profile.png` | Radial temperature profile at the end of the pulse (stretch goal) |
| `outputs/fig4_movies_9p2mW.png` | Labelled regions from S1 and S2 at 9.2 mW |
| `outputs/stage_effects.csv` | MoSe₂ at 9.2 mW for each film stage, 10 ms and 300 µs |
| `outputs/stage_power_map.csv` | Model temperature at the edges of each observed regime |
| `outputs/stage_damage_ratio_check.csv` | Damage-threshold check, graphene against MoSe₂ |
| `outputs/interface_check.csv` | Film-to-substrate temperature step for a range of interface conductances |
| `outputs/extra_checks.csv` | Results of `extra_checks.py` |
| `outputs/composite_absorption.csv` | Absorptance at 785 nm of 1L WSe₂, 1L MoSe₂ and their stack against temperature |
| `outputs/composite_amorphous.csv` | Heating with optics-corrected precursor absorptance |
| `outputs/composite_selfconsistent.csv` | Crystalline WSe₂ on MoSe₂, temperature solved with absorption that follows temperature |
| `outputs/fig6_composite.png` | Composite optics and the self-consistent crystalline case |
| `outputs/staged_film_states.csv` | Measured film state per power step, both movies |
| `outputs/staged_summary.csv` | Stage-resolved end-of-pulse temperatures along the staircase |
| `outputs/fig7_staged.png` | Measured crystallinity and the stage-resolved model |
| `outputs/fig5_stages.png` | Regimes on the model temperature scale, and stage effect on the pulse-width answer |

`REPORT.md` gives the answers, the recommendation, physical checks against the experiment and the limitations. `APPENDIX.md` holds further checks (interface and strain, heterostructure optics, the stage-resolved model, smaller review questions).

## Data and credits

- **Paper and movies.** Liu, C., Lin, Y.-C. et al. "Understanding Substrate-Guided Assembly in van der Waals Epitaxy by in Situ Laser Crystallization within a Transmission Electron Microscope", *ACS Nano* **15**, 8638 (2021), doi:10.1021/acsnano.1c00571. The supplementary movies are CC BY-NC 4.0. The extracted frames in `data/frames/` keep that licence.
- **Optical constants.** Hsu et al., *Adv. Opt. Mater.* 7, 1900239 (2019) and Gu et al., *Nanoscale* 11, 22762 (2019), via the refractiveindex.info database (CC0).
- **CSV tables.** The four CSV tables in `data/` come from the Waviks challenge starter package. They were digitised from the paper and its SI.
- **Code.** MIT licence.

Some of this work was prepared before the official hackathon start, and this is declared in the submission.

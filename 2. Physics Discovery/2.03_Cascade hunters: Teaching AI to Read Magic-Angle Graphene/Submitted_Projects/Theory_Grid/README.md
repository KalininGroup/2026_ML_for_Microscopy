# cascade-hunters-nfm

[日本語版](README.ja.md)

Solution for [Cascade Hunters](https://omniscale-ai.github.io/cascade-hunters), a challenge of the Machine Learning for Microscopy Hackathon 3: infer the twist angle θ, the dielectric constant ε and the tunnelling ratio w0/w1 of magic-angle graphene from STM cascade maps.

A CNN turns a map into a feature vector, and a conditional [Normalizing Flow Map](https://arxiv.org/abs/2610.22711) turns the features into a posterior over the parameters.

## Results in short

- **Task 2.** The network names the exact grid point for every one of 12,000 fresh simulated maps. Its dev score is 1.000.
- **Task 1.** The theory of the grid reproduces the cascade itself, but it misses three features of the real maps. The clearest one is a branch that stands still.
- **Task 3.** The real maps lie outside the grid: their flat band has two levels, not one. No parameter of the grid does this, but strain does. New QMC calculations with strain come closer to each of the four STM maps than every cascade of the grid. They place the two maps of one device at ε = 5.3 and 7.4, around the usual value 6.

## Task 2: identify the model point

| Model | Dev score (60 maps) | Score on 12,000 fresh maps | −log p(truth) on fresh maps |
|---|---|---|---|
| CNN + Normalizing Flow Map, submitted | 1.000 | 1.000 | 0.000008 |
| CNN + softmax classifier, control | 1.000 | 1.000 | 0.000013 |
| Official baseline | 0.833 | – | – |

Fresh maps come from the official generator with new random numbers. The submitted model names the exact grid point for every one of them, at all three difficulty levels.

The score is at its ceiling, so it cannot show an advantage of the flow. The control (`--head classifier`) has the same encoder and the same training, and it gets there sooner: at step 1000 its −log p is 0.0001, that of the flow 0.0076.

### Reproduce the submission

Requires Linux, an NVIDIA GPU with a driver for CUDA 13, 15 GB of free disk space and [uv](https://docs.astral.sh/uv/). The times are for a DGX Spark (aarch64).

```bash
uv sync
uv run pytest
uv run python -m cascade_sol.train --name nfm                                     # 14 minutes
uv run python -m cascade_sol.submit --run runs/nfm --output submissions/nfm.csv   # prints the dev score
```

On first use, the dataset is downloaded (300 MB) and 100,000 training maps are simulated (1 minute, 3.2 GB in `~/.cache/cascade-sol`). All settings are in [config.py](src/cascade_sol/config.py) and can be changed on the command line (`--help`).

### How it works

1. **Simulate.** The official generator distorts the 86 theory cascades like an STM does: shifted and stretched axes, blur, background and noise, at the official strengths.
2. **Canonical map.** Every map goes onto one bias × filling grid. Each gate column is divided by its mean, because its scale is arbitrary, and missing pixels are marked.
3. **Encoder.** A small residual CNN. It keeps the position of every line, because the positions carry the physics, and it also sees the map on a compressed scale, which shows weak lines next to peaks that are a hundred times stronger.
4. **Flow.** The training labels lie on 86 isolated points, where a flow trained by maximum likelihood breaks down. NFM-D learns the density of slightly noised labels instead, here with an autoregressive spline flow.
5. **Answer.** The density at a small noise level gives a probability for each of the 86 grid points. The submission contains the most probable point and its uncertainty.

### How many maps it needs

![Error against the number of distinct training maps](analysis/figures/data_size.png)

Every point is a training of 2000 steps. With 1000 maps the network memorises its training data and finds the exact point for only 91.6 % of the hard fresh maps. From 30,000 maps on it finds all of them, and more maps change nothing. The submitted model uses 100,000 to leave a margin. The score is more forgiving than that: it is 0.998 already with 1000 maps.

More maps mean more calibrations, blurs, backgrounds and noise, not more physics: all of them come from the same 86 cascades.

## Task 1: theory against experiment

![Branches of three samples, of an IPT cascade, and of QMC without and with strain](analysis/figures/branches.png)

*Curvature of dI/dV along energy, which shows weak branches next to strong backgrounds. The arrows mark the splitting at zero filling. The IPT cascade was computed at the ε that gives it the splitting of Wong and Oh. The two QMC cascades are new calculations (Task 3). The last one uses the standard ε = 6 and the strain stated for Oh 2021: nothing in it is fitted.*

| Map | Splitting at ν = 0 | First branch reaches the Fermi level at | Far branch moves by | Pinned windows, ν > 0 |
|---|---|---|---|---|
| Choi 2021 | 28 meV | ν = 0.70 | 1.0 meV | 1.05–3.04, 3.26–3.63 |
| Wong 2020 | 45 meV | ν = 0.84 | 1.3 meV | none |
| Oh 2021, same device | 44 meV | ν = 0.83 | 1.0 meV | 0.57–1.72, 1.85–2.10, 2.17–2.56, 2.66–2.84, 3.11–3.55 |
| IPT fitted to Choi, ε = 11.6 | 29 meV | ν = 0.30 | 16.5 meV | 0.30–0.80, 1.40–1.80, 2.40–2.80, 3.30–3.90 |
| IPT fitted to Wong and Oh, ε = 7.4 | 46 meV | ν = 0.30 | 15.8 meV | 0.30–0.80, 1.40–1.80, 2.40–2.80, 3.30–3.90 |
| IPT, ε = 6 | 55 meV | ν = 0.40 | 20.2 meV | 0.40–0.70, 1.40–1.80, 2.40–2.80, 3.40–3.80 |
| QMC of the dataset, ε = 6 | 25 meV | ν = 0.14 | 16.1 meV | 0.14–0.89, 1.12–1.99, 2.15–2.97, 3.22–3.90 |
| QMC, ε = 6 | 26 meV | ν = 0.20 | 23.7 meV | 0.20–0.90, 1.20–1.90, 2.20–2.90, 3.20–3.90 |
| **QMC, ε = 6, 0.4 % strain** | 47 meV | ν = 0.80 | 6.6 meV | 0.80–1.50, 1.70–4.00 |

*The far branch is the one across the gap, followed from ν = −2.5 to −0.5. The rows with ε = 6 and no strain have the same parameters, except for θ: 1.06° in IPT and 1.05° in QMC. All values are read with one fixed setting, which Task 3 varies to estimate the reading error.*

**Theory works** for the cascade itself: for every added electron, a new branch comes down to the Fermi level.

**Theory without strain fails** in three places, in all 86 IPT cascades and in both QMC calculations:

- The first branch reaches the Fermi level too early: at ν = 0.1–0.4, against 0.7–0.8 in the experiments.
- The far branch moves with the filling. In the experiments it stands still, near 15 meV (Wong 2020), 22 meV (Oh 2021) and 17 meV (Choi 2021).
- There is one pinned window per electron. In the experiments the windows are irregular, and some are much longer.

**Strain improves all three at once**, as the last map shows. Task 3 therefore places the samples with strain.

## Task 3: where the real samples sit

**Result.** No point of the grid fits the four STM maps of the dataset (those without a magnetic field). The maps show what is missing: their flat band has two levels, not one. Strain does exactly this. With two levels and an accurate solver, the two maps of one device sit at ε = 5.3 (Wong 2020) and ε = 7.4 (Oh 2021), on both sides of 6, the value that calculations usually assume. With one level, the same solver needs ε = 3.2. For the two maps on AB sites, only the strain can be read. No map determines θ or w0/w1.

### The maps show that something is missing

Wong 2020 and Oh 2021 were measured on one device, so they share ε and w0/w1. On the grid, two such maps have a correlation of at least 0.28, whatever their θ. These two have 0.07. Measurement errors do not explain this: Wong 2020 and Choi 2021 differ in device, substrate and site, and yet their correlation is 0.52.

What sets these maps apart is the energy of the far branch: 15.4 meV for Wong and 17.0 meV for Choi, but 22.5 meV for Oh. On the grid the far branch never stands still, so no parameter there can set this energy.

### What is missing: two levels, as strain makes them

Strain splits the flat band into two levels with room for four electrons each, 51 meV apart per 1 % of strain. [Crippa et al.](https://arxiv.org/abs/2509.19436) showed that one of the two levels then stays inactive and appears as a still branch, whose energy depends on the strain. The dataset has one such cascade, at ε = 6 and 0.15 % strain. To place the samples, this repository adds a QMC solver with strain and 60 new calculations, with 0 to 0.5 % strain and ε from 4 to 20: 11 cascades and 49 points around ν = 0.

![Far branch against strain, agreement of whole maps against strain, and splitting against the dielectric constant](analysis/figures/samples.png)

*Grey is QMC, colours are experiments, and bars cover 81 ways to read a map. Left: the line is the distance between the two levels; at 0.1 % they are too close to be told apart. Middle: correlation of the sharpened maps; the first column is the best of the 86 IPT cascades. Right: dots are calculations, lines are one common fit to all of them.*

Two branch energies drive the fit. Pinned windows and resets do not, because they differ between the two maps of one device. The fit has two steps and a check:

1. **The far branch measures the strain.** An electron feels the same repulsion in both levels. While one level sits at the Fermi level, the other one therefore appears at the distance between them, whatever ε is. The calculations confirm it: in the median over the filling, the branch lies at 10.6, 15.4, 20.2 and 25.0 meV for 0.2, 0.3, 0.4 and 0.5 % strain, and the levels are 10.2, 15.2, 20.3 and 25.4 meV apart. At 0.4 %, it stays at 20.2 meV for ε = 10 and for 5.8 K.
2. **The splitting at ν = 0 then measures ε.** It is the distance between the levels plus the cost of the repulsion, which is proportional to 1/ε.
3. **Check: whole maps**, without any chosen feature. For each of the four maps, the QMC cascade with the highest correlation has the strain of step 1. It beats all 86 IPT cascades, for Oh 2021 with 0.36 against 0.21.

| Sample | Site | Strain in the paper | Strain from the far branch | Strain of the most similar map | ε from IPT | ε from QMC without strain | ε from QMC with strain |
|---|---|---|---|---|---|---|---|
| Oh 2021 | AA | 0.4 % | 0.44 % | 0.4–0.5 % | 7.4 | 3.2 | **7.4 (7.1–7.7)** |
| Wong 2020, same device | AA | 0.1 % | 0.30 % | 0.3 % | 7.3 | 3.2 | **5.3 (4.8–5.5)** |
| Wong 2020, device B | AB | 0.2 % | 0.20 % | 0.2 % | – | – | – |
| Choi 2021 | AB | below 0.3 % | 0.33 % | 0.3 % | 11.6 | 5.3 | – |

*Ranges cover 81 ways to read a map. AB sites: see below.*

### Does strain bring theory closer to the samples?

Yes, clearly for Oh 2021 and partly for Wong 2020. These cascades were computed with the strain and the ε of the fit (medians of the 81 readings):

| | Splitting | First branch arrives at | Far branch at | Far branch moves by | Correlation with the sample |
|---|---|---|---|---|---|
| **Oh 2021** | 44.5 meV | ν = 0.83 | 22.5 meV | 1.0 meV | |
| QMC, 0.44 % strain, ε = 7.4 | 46.4 meV | ν = 0.80 | 22.6 meV | 5.9 meV | 0.38 |
| **Wong 2020** | 45.2 meV | ν = 0.84 | 15.4 meV | 1.6 meV | |
| QMC, 0.30 % strain, ε = 5.3 | 44.8 meV | ν = 0.70 | 16.2 meV | 11.0 meV | 0.27 |
| The 86 cascades of the grid | 30–90 meV | ν = 0.20–0.40 | 16–31 meV | 11–28 meV | at most 0.21 |

The splitting and the far branch were fitted. The arrival of the first branch was not, and it comes out much closer than anywhere on the grid. What is still missing is the stillness of the far branch: in the calculations it jumps at every reset, in the experiments it does not.

### How sure this is

**Is it strain?** For Oh 2021 and device B, the two levels are as far apart as the stated strain predicts. For Wong 2020, they are as far apart as 0.30 % would make them, not 0.1 %. The four other maps of this device (Extended Data Fig. 2 of [Wong et al.](https://arxiv.org/abs/1912.06145)) show the same excess: the far branch lies at 9 meV for 0 % strain, 11 meV for 0.1 % and 20–21 meV for 0.2 %, where strain alone would give 0, 5 and 10 meV. So the two levels are there, but strain explains only a part of their distance: 6–11 meV remain in these five maps, against 2 meV in Oh 2021. The authors also describe their maps with two flat bands, 16 meV apart; the fit gives 15.4 meV.

**How well is ε known?** To about ±1.5. One device should have one ε, and its two maps differ by 2. Calculations with a known ε = 6 show errors of the same size, except in the last row:

| Calculation with ε = 6 | ε found by step 2 |
|---|---|
| 0.4 % strain, part of the fit | 6.1 |
| the same, θ = 1.00° or 1.10° instead of 1.05° | 5.8 or 6.1 |
| the same, w0/w1 = 0.7 or 0.9 instead of 0.8 | 7.6 or 4.7 |
| the same, 5.8 K instead of 11.6 K | 5.8 |
| the same, relaxed lattice | 6.1 |
| 0.15 % strain, relaxed lattice | 6.8 |
| 0.15 % strain, relaxed lattice, QMC of the dataset | 8.9 |

The last two rows have the same parameters. The two QMC calculations differ in the splitting, 32 meV here against 27 meV in the dataset, and the reason is not known. If the smaller splitting is right, ε is 6.0 for Oh 2021 and 4.5 for Wong 2020. Fitted to calculations with a relaxed lattice, it is 7.2 and 4.9. The usual 6 stands for hBN on both sides; an STM sample is open on one side, so a smaller ε would be plausible as well. θ hardly changes the splitting, so the fit makes no statement that the measured twist angles could test.

**Solver bias.** At the same parameters, IPT gives twice the splitting of QMC, and it lacks the strain, which would widen the splitting further. The two errors cancel, so IPT finds a plausible ε = 7.4 for the wrong reason. Its pinned windows are biased as well: they are 0.3–0.4 electrons wide instead of 0.7–0.9, and they end 0.1–0.2 earlier.

**AB sites.** Device B and Choi 2021 were measured on AB sites, while the calculated electrons sit on AA sites. The distance between the two levels does not depend on the site, but the splitting does: read in the same way, it would give ε above 15.

**Order or temperature instead of strain?** In the ordered state (QMC of the dataset at 5.8 K), the first branch arrives even earlier, and the far branch moves as much as without strain. At 46 K both features come closer to the experiment, but the experiments ran at 6 K or below.

### Why the network is not used here

| Map | Answer (θ, ε, w0/w1) | Stated probability | Distance from the training data |
|---|---|---|---|
| IPT, truth 1.06°, 6, 0.8 | 1.06°, 6, 0.8 | 1.00 | 0.1 |
| QMC, truth 1.05°, 6, 0.8 | 1.02°, 8, 0.8 | 0.64 | 4.5 |
| Wong 2020 | 1.10°, 7, 0.8 | 0.52 | 4.2 |
| Wong 2020, fine scan | 1.10°, 7, 0.8 | 0.53 | 4.2 |
| Oh 2021, same device | 1.08°, 10, 0.8 | 0.91 | 3.1 |
| Choi 2021 | 1.08°, 7, 0.8 | 1.00 | 3.5 |

*Distance: to the nearest of 1000 simulated maps in feature space. 99 % of the simulated maps stay below 1.*

The network reads an IPT map correctly, also without noise. But it names a wrong point for the QMC map, and it places one device at ε = 7 and at ε = 10. The control of Task 2 is just as good on IPT maps, but it names other points for the same maps: 1.00°, 10, 0.7 for QMC and 1.08°, 4, 0.7 for Wong 2020. The network has learned IPT together with its bias, so neither its answers nor its probabilities hold for real samples.

## Analysis scripts

```bash
uv run python analysis/compare_branches.py                              # Task 1
uv run python analysis/place_samples.py                                 # Task 3
uv run python -m cascade_sol.train --name classifier --head classifier  # the control; 10 minutes
uv run python analysis/out_of_domain.py                                 # both networks on real maps; needs runs/nfm, too
uv run python analysis/run_qmc.py                                       # the QMC calculations with strain; 3 hours
uv run python analysis/run_solver.py                                    # the two fitted IPT cascades; 12 minutes
for n in 1000 3000 10000 30000 100000 300000 1000000; do
  uv run python -m cascade_sol.train --name maps-$n --train-maps.count $n --training.steps 2000
done
uv run python analysis/data_size.py
```

The results of `run_qmc.py` and `run_solver.py` are stored in `analysis/cascades/`, so the figures do not need a new calculation. The Monte Carlo has fixed seeds: a second run on the same machine gave identical files.

**Accuracy of the QMC solver.** The method is that of the QMC data in the dataset: dynamical mean field theory, continuous-time quantum Monte Carlo (CT-HYB) and maximum entropy for the spectra. The strain terms are those of [Herzog-Arbeitman et al.](https://arxiv.org/abs/2405.13880) `tests/test_solver.py` checks the Monte Carlo against an exactly solvable case. Two cascades can be compared with the dataset:

| ε = 6 | Splitting | First branch arrives at | Far branch | Correlation of the maps |
|---|---|---|---|---|
| No strain | 26 meV (dataset: 25) | ν = 0.20 (0.14) | moves in both | 0.96 |
| 0.15 % strain, relaxed lattice | 32 meV (27) | ν = 0.45 (0.40) | 9.0 meV (9.0) | 0.86 |

**Accuracy of the IPT cascades.** `run_solver.py` follows the procedure of the dataset and first recomputes one of its cascades (ε = 6). 38 of the 39 fillings agree within 0.7 %. The last one, ν = 1.8, lies on a reset, where the model has two solutions: the dataset contains the other one.

## Layout

```
src/cascade_sol/
  config.py      every default
  data/          simulation, canonical maps, labels, branch features
  models/        encoder, spline flow, NFM-D head, classifier control
  solver/        QMC with strain: model, Monte Carlo, mean field, spectra
  train.py       training loop
  posterior.py   trained model to grid probabilities
  scoring.py     probabilities to answers and metrics
  submit.py      dev score and submission file
analysis/        one script per figure or table, and all computed cascades
submissions/     submitted answers
tests/
```

The official starter kit and solver are pinned in `pyproject.toml`, and the dataset revision in `src/cascade_sol/data/__init__.py`.

If the repository is on a network file system, put the virtual environment on a local disk before `uv sync`:

```bash
mkdir -p ~/.local/share/venvs/cascade-hunters-nfm
ln -s ~/.local/share/venvs/cascade-hunters-nfm .venv
```

## Sources and licences

The code is available under the [MIT licence](LICENSE), like the official starter kit and solver. The data are not part of this repository: they are downloaded from the dataset of the challenge and keep their own terms.

| Data | Source | Terms |
|---|---|---|
| Wong 2020 | D. Wong et al., [Nature 582, 198 (2020)](https://doi.org/10.1038/s41586-020-2339-0), [data](https://doi.org/10.5281/zenodo.3653524) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Oh 2021 | M. Oh et al., [Nature 600, 240 (2021)](https://doi.org/10.1038/s41586-021-04121-x), [data](https://doi.org/10.5281/zenodo.5722484) | CC BY 4.0 |
| Choi 2021 | Y. Choi et al., [Nature Physics 17, 1375 (2021)](https://doi.org/10.1038/s41567-021-01359-0), [data](https://doi.org/10.5281/zenodo.5173159) | CC BY 4.0 |
| QMC spectra | G. Rai, L. Crippa et al., [Phys. Rev. X 14, 031045 (2024)](https://doi.org/10.1103/PhysRevX.14.031045) | provided by L. Crippa for the challenge |
| Strain and relaxation terms of the QMC solver | J. Herzog-Arbeitman et al., [arXiv:2405.13880](https://arxiv.org/abs/2405.13880) | – |
| IPT cascades and simulated maps | the organisers of the challenge, with the parameters of D. Călugăru et al., [arXiv:2303.03429](https://arxiv.org/abs/2303.03429) | CC BY 4.0 |

*Changes to the data: the figures show the maps against the filling instead of the gate voltage, and sharpened along the energy axis.*

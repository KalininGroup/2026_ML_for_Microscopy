# Cascade Hunters: Teaching AI to Read Magic-Angle Graphene

*A challenge of the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/), 15–17 December 2026.*
Code: [github.com/omniscale-ai/cascade-hunters](https://github.com/omniscale-ai/cascade-hunters) ·
Data: [huggingface.co/datasets/omniscale-ai/cascade-hunters](https://huggingface.co/datasets/omniscale-ai/cascade-hunters)

**Prize fund: 1,500 USD.** Submit through the form [forms.gle/fUJh65WQHAHHuTGy5](https://forms.gle/fUJh65WQHAHHuTGy5).

## Cascade Hunter solution

![Cascade Hunter pipeline](cascade_hunter_pipeline.png)

Our solution uses analysis by synthesis: physics-informed gate-map search proposes candidates, exact forward-model fits profile instrument nuisance parameters, and a calibrated near-hit-aware decision ranks the 86 theory nodes. The editable [Excalidraw pipeline](cascade_hunter_pipeline.excalidraw), [project write-up](Cascade_Hunter_Project_Write-Up.pdf), and [presentation](Cascade_Hunter_Project_Presentation.pdf) are included in this repository.

## The cascade
Two graphene sheets twisted by about 1.1° form a moiré pattern with a period of ~13 nm. At this "magic" angle the lowest electronic bands
become almost flat, so the kinetic energy of the electrons is tiny and their mutual repulsion takes over.

Scanning tunnelling spectroscopy measures the local density of states (dI/dV) against energy (the bias) while a gate sets the electron
density, i.e. the filling ν of the flat bands from −4 (empty) to +4 (full). Near the magic angle the spectrum shows a **cascade**:
- as ν grows, the main spectral peak moves to the Fermi energy and *sticks* there;
- then, at nearly every integer ν, it *resets*: it jumps away and starts again.

The cascade is a fingerprint of strong correlations. It was first seen in 2019–2020 and has been measured by many groups since.

## The theory
The minimal accepted description is the **topological heavy-fermion (THF) model**:
- strongly localised *f* electrons on the moiré sites;
- light, dispersive *c* electrons around them.

Its parameters (twist angle θ, screening by the environment ε, interlayer tunnelling ratio w0/w1, gate distance) follow from the geometry. Several of them are known only to about 10 %.

Solving the model needs many-body methods:
- **Dynamical mean-field theory (DMFT) with the IPT solver** is fast: about 20 minutes per cascade. Its approximation is known to make the pinned windows narrower and the resets earlier.
- **DMFT with quantum Monte Carlo (CT-QMC)** is accurate but costly. We provide published-quality reference spectra.

## From theory to a microscope image
A measured map is not the theoretical spectral function. The microscope:
- broadens it (temperature, lock-in modulation);
- adds noise and tip glitches;
- distorts the axes. The gate-to-filling calibration is known only roughly, the bias has an offset, and the tip itself gates the sample.

Our **pseudo-experiments** pass theory cascades through such a forward model at three difficulty levels. We know their answers; you don't.

## The tasks
1. **Compare.** Extract features (pinned windows, resets, branch energies) from experiment and theory. Where does theory work, and where does it fail?
2. **Identify (scored).** Predict θ, ε and w0/w1 of each test pseudo-experiment, with uncertainties.
3. **Explore.** Place the real samples in parameter space, using the solver between grid points. Is the best fit where theory expects it, or does it point to missing physics?
   - Fit blind, from the spectra alone. Compare with the twist angle the authors measured (`twist_angle_deg`) only afterwards: it tests your fit and is not an input to it.
   - Judged on the argument: which cascade features drive the fit (pinned windows, resets, branch energies); whether two measurements of one device (Wong 2020 and Oh 2021) agree; whether you checked the IPT bias (narrower windows, earlier resets) against the QMC reference.
   - Your code must reproduce the fit from the spectra: the submission needs a link to a public repository.

**Stretch goal: go beyond the grid.** Compute new cascades with the solver at points we did not sample: finer steps in θ, ε and w0/w1 (`cascade_hunters.params.write_params`), or another temperature (`--T`). Show whether they bring theory closer to a real sample. Check the solver against the QMC reference first: IPT makes the pinned windows narrower and the resets earlier. Cost: about 20 minutes per cascade on 12 cores; one filling point fits on Colab ([03_run_the_solver](https://github.com/omniscale-ai/cascade-hunters/blob/main/notebooks/03_run_the_solver.ipynb)). Not scored; we review it with task 3.

## What you get
| | |
|---|---|
| Real data | STM cascades of Wong 2020, Oh 2021 and Choi 2021; planar tunnelling and compressibility of Zhang 2026; optical sensing of Hu 2025 (all CC BY 4.0). New: momentum-resolved cascades from the quantum twisting microscope and μ(ν) of Xiao 2026, and local compressibility of Yu 2022, shared by their authors for this hackathon. All with their calibrations |
| Theory | 86 IPT cascades on a grid (θ 1.00–1.10°, ε 4–10, w0/w1 0.7–0.9) and the CT-QMC reference |
| Pseudo-experiments | 60 with answers (dev) and 240 without (test) |
| Code | loaders, the forward model, a baseline, the scorer, and the solver [tbg-ipt](https://github.com/omniscale-ai/tbg-ipt) |

## Scoring
Per level, we count:
- **exact hits:** all of θ, ε and w0/w1 right;
- **near hits:** |Δθ| ≤ 0.02°, |Δε| ≤ 1 and the same w0/w1.

The overall score is the near-hit rate weighted easy 1 : medium 2 : hard 3. If you give uncertainties, the 2σ coverage is reported too.

The baseline (correlation with the nominal calibration) reaches, on the test split, 89 / 80 / 57 % exact hits and 99 / 96 / 71 % near hits; overall 0.842. On the 60 dev items (notebook 02) it gets 0.833: the dev split is small, so its score is noisy. The test set was replaced on 15 December 2026 (new ids, secret seed): download `pseudo/` again if you have the old one. Real experiments are judged on consistency and argument.

**Submit** through the form [https://forms.gle/fUJh65WQHAHHuTGy5](https://forms.gle/fUJh65WQHAHHuTGy5): the CSV and a link to a public repository with code that reproduces it (required). Format: [submissions/](https://github.com/omniscale-ai/cascade-hunters/tree/main/submissions).

## FAQ
- **Do I need to know physics?** No. The notebooks get you from zero to a submission. Physicists from the organising team are on the hackathon channel.
- **Do I need a GPU?** No. Everything runs on a laptop; the solver is CPU-only (numba).
- **Can I use the theory grid to train a model?** Yes. That is the point. You can also generate more pseudo-experiments with `cascade_hunters.forward`.

## Credits
- THF model and DMFT: Rai, Crippa et al., PRX 14, 031045 (2024).
- Parameters: Călugăru et al., arXiv:2303.03429.
- Data: the authors of each experiment, cited in the dataset.
- Organisers: Andrey Ustyuzhanin (Constructor), Tim Wehling, Alexander Lichtenstein, Lorenzo Crippa (University of Hamburg).

---
pretty_name: "Cascade Hunters: theory and experiment of magic-angle graphene cascades"
license: other
license_details: "Code-generated theory (theory/ipt, pseudo): CC BY 4.0. theory/qmc: provided by L. Crippa, cite as below. experiment/*: each folder keeps the licence of its source (all CC BY 4.0)."
language: [en]
tags: [physics, condensed-matter, twisted-bilayer-graphene, scanning-tunneling-spectroscopy, dmft, simulation-based-inference]
size_categories: [n<1K]
---

# Cascade Hunters: dataset

Dataset of the challenge **Cascade Hunters: Teaching AI to Read Magic-Angle Graphene**, part of the Machine Learning for Microscopy Hackathon 3 (15–17 December 2026, https://kaliningroup.github.io/mic_hackathon_3/).
Starter kit and task description: https://github.com/omniscale-ai/cascade-hunters

Near the magic angle, the flat-band spectrum of twisted bilayer graphene shows a *cascade* in tunnelling spectroscopy: as the filling ν changes, the spectral peak repeatedly locks to the Fermi energy and then resets. This dataset puts side by side:
- theoretical cascades from many-body theory;
- the same theory passed through a model of the STM measurement, with hidden answers;
- real measurements.

## Contents

| Folder | What | Size |
|---|---|---|
| `theory/ipt/` | 86 cascades A(ω, ν) of the topological heavy-fermion (THF) model from fast approximate theory (DMFT with real-axis IPT, solver [tbg-ipt](https://github.com/omniscale-ai/tbg-ipt)). Grid: twist angle θ = 1.00–1.10° (step 0.02), dielectric constant ε = 4–10, w0/w1 = 0.7/0.8/0.9, gate distance ξ = 10 nm, T = 11.6 K, ν = 0…4 (step 0.1). `index.csv` lists the parameters. | ~120 MB |
| `theory/qmc/` | Accurate reference spectra: DMFT with CT-QMC, as provided by L. Crippa (README inside) | ~120 MB |
| `pseudo/dev/` | 60 pseudo-experiments (20 per difficulty level) with answers in `answers.csv`, for validating your method | |
| `pseudo/test/` | 240 pseudo-experiments without answers; submit your predictions to be scored | |
| `experiment/` | Real STM / tunnelling / compressibility data under CC BY 4.0: Wong 2020, Oh 2021, Choi 2021 (Nat. Phys.), Hu 2025, Zhang 2026, one folder each with its own README and citation | |

### theory/ipt/<name>.npz
| Key | Meaning |
|---|---|
| `w` | frequency ω relative to E_F, in meV, ±300 meV |
| `nu` | fillings of the converged points, ν ≥ 0 |
| `A_f`, `A_c` | f- and c-projected local spectral functions, (n_nu, n_w) |
| `sigma` | f self-energy Σ(ω) |
| `mu`, `n_f` | chemical potential and f occupancy |
| `params_json` | THF parameters, from the tables of Călugăru et al., arXiv:2303.03429 |

The ν < 0 side follows from particle-hole symmetry, A(ω, −ν) = A(−ω, ν). A few points near the resets did not converge and are missing; there are 38–41 points per cascade.

### pseudo/<split>/pe_XXXX/
- `bias.npy` (mV), `gate.npy` (V), `didv.npy` (nS) and `current.npy` (nA); the arrays are (n_bias, n_gate), on the grid of Wong et al. 2020.
- `meta.json` gives the difficulty level and the *nominal* gate calibration (ν = V_g / 9.5 V). The true calibration is distorted on purpose.

Each pseudo-experiment is one grid cascade, mirrored to ν = −4…4, passed through a model of the measurement. The model includes:
- thermal and lock-in broadening;
- noise and tip glitches;
- filling inhomogeneity;
- miscalibration of the gate and bias;
- tip-induced gating.

There are three levels: easy, medium and hard. The answer is the generating grid point (θ, ε, w0/w1).

**Baseline.** On the test split, a simple correlation matcher finds the exact grid point / a near one (within 0.02° and Δε ≤ 1, same w0/w1) in 88/100 % (easy), 66/89 % (medium) and 57/78 % (hard) of cases; overall score 0.850 (near-hit rate weighted 1:2:3). Beat it. Code, notebooks and the scorer: https://github.com/omniscale-ai/cascade-hunters

## Citation
- This dataset and the solver: tbg-ipt, https://github.com/omniscale-ai/tbg-ipt (MIT).
- THF model and DMFT: G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024).
- THF parameters: D. Călugăru et al., arXiv:2303.03429.
- Experimental data: the paper of each folder in `experiment/`, as given in its README.

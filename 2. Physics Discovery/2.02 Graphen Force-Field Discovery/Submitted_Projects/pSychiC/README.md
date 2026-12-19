# Challenge 2.2 — Graphene Force-Field Discovery (`micro_hack2.2`)

**Team:** `pSychiC forcefield` (`Si` & `C`)  
**Author:** Nikhil Komalla (`nxk5431@psu.edu`)  
**Focus:** Recovering quantitative 3D interatomic interaction laws, forces $F(r) = -\mathrm{d}U/\mathrm{d}r$, and knock-on beam dynamics from a 50-frame 2D HAADF-STEM video of Si-doped graphene, benchmarked directly against **26 converged Quantum ESPRESSO PBE+D3 DFT calculations**.

---

## Quickstart: Test & Evaluate the Force Field

Clone the repo and run the standalone evaluation script (automatically runs on CPU or CUDA):

```bash
git clone https://github.com/Nikhil-Komalla/micro_hack2.2.git
cd micro_hack2.2
pip install -r requirements.txt

# Evaluate analytical U(r)/F(r) laws + Stage-2 Ep-143 QE-DFT MACE-FT on unseen holdouts & 5x5 supercells
python evaluate_forcefield.py

# Optional: also evaluate all 19 training DFT slabs and pt_head crystal replay retention
python evaluate_forcefield.py --full
```

---

## Key Results & QE PBE+D3 Benchmark (`Epoch 143`)

Two-stage multi-head MACE fine-tuning (**Stage 1 Ep 59**: force-weighted adaptation $\to$ **Stage 2 Ep 143**: `energy_weight=20` energy calibration with Materials Project `pt_head` replay) on converged Penn State Roar Collab **Quantum ESPRESSO PBE+D3 PAW** DFT data (`19` train / `5` strictly unseen holdout slabs + `500` MPtrj replay structures):

| Model (`cpu float32`) | Unseen QE ($n=5$) All-F / **Si-F** ($R^2$) | Unseen **Raw-E** / **Lin-E** (meV/at) | All-24 QE All-F / **Si-F** (Within-E) | $5\times 5$ $\text{C--C } r_0$ ($k_{\text{CC}}$) | $5\times 5$ $\text{Si--C}_3\; d_{2\text{D}}$ / $\text{Si--Si } d_{2\text{D}}$ |
|---|---|---|---|---|---|
| `MACE-MP-0` (Zero-Shot) | `933` / `3,735 meV/Å` (`0.954`) | `249.8 eV/at*` / `12.7` | `963` / `3,827` (`16.8`) | `1.427 Å` (`45.4`) | `1.577` / `2.005 Å` |
| `MatterSim-1M` | `425` / `1,618 meV/Å` (`0.991`) | `249.9 eV/at*` / `8.5` | `427` / `1,420` (`5.5`) | `1.425 Å` (`46.9`) | `1.577` / `1.852 Å` |
| `QE-DFT MACE-FT` Stage 1 (Ep 59) | `227.3` / `892 meV/Å` (`0.997`) | `1,797.2` / `17.2` | `155.8` / `456` (`15.2`) | `1.406 Å` (`50.5`) | `1.580` / `1.950 Å` |
| **`QE-DFT MACE-FT` Stage 2 (Ep 143)** | **`227.2` / `879 meV/Å` (`0.997`)** | **`15.6` / `3.5`** | **`139.2` / `435` (`4.7`)** | **`1.429 Å` (`50.4`)** | **`1.610` / `1.905 Å`** |

*\*Zero-shot baselines use different isolated-atom pseudopotential offsets; Stage-2 Epoch 143 matches QE PAW PBE+D3 energies directly.*

![QE-DFT MACE-FT Benchmark](figs/fig31_qe_dft_mace_ft_analysis.png)

### Analytical Laws & 50-Frame Physical Validation
- **Image-Plane Calibration & Debiasing:** Joint lattice/FFT calibration fixed the mislabeled 16 nm header to `0.15643 Å/px` (`8.009 nm` FOV, `1.415 Å` C–C), mask-normalized `g(r)` across `18.6%` voids/amorphous regions, and Gaussian Si-halo subtraction recovered `71` occluded 3rd C neighbors (`Si–C₃ = 1.542 Å`).
- **Closed-Form $U(r)$ & Drift-Free Dynamics:** Radial MLE selects asymmetric **Morse** for soft Si–C (`r₀ = 1.598 Å` all / `1.542 Å` clean `Si–C₃`) and **Harmonic** for stiff C–C (`r₀ = 1.409 Å`) with Stillinger–Weber angles (`118.9°` / `109.3°`). Paired $\Delta d = d(t+1)-d(t)$ cancels `5.41 Å` stage drift to recover true graphene stiffness **`k_CC = 43.2 eV/Å²`** (`k_SiC/k_CC = 0.253` vs. `0.231` static).
- **6-Motif MaxEnt & Beam Kinetics:** Combining 6 motifs (`pristine`, `Si–C₃`, `Si–C₄`, `Si–C₂`, `4-vac Si–Si` dimer, Stone–Wales `Si–5775`) under 2–3 kK beam excitation matches **all 50 STEM frames** inside the `0.065 Å` noise floor (`W₁ = 0.0092 Å` C–C, `0.0237 Å` Si–C, `0.81°` C–C–C, `3.14°` C–Si–C) and links `209` Si hops via CI-NEB (`1.52 / 6.31 eV`) and NVE knock-on MD (`Td = 2.20 / 12.0 eV`) to a `12.4 pA` beam current.

![Full 50-Frame Match](figs/fig28_full50_4obs_match.png)

---

## Repository Structure

```text
micro_hack2.2/
├── evaluate_forcefield.py                  # Standalone evaluation & 5x5 supercell test script
├── requirements.txt                        # Lightweight Python dependencies
├── LICENSE                                 # MIT License
├── models/
│   └── si_graphene_qe_multihead_ep143.model  # Stage-2 Ep-143 QE PBE+D3 Multi-Head MACE model (42.6 MB)
├── data/
│   ├── dft_train_si_graphene.extxyz        # 19 converged Roar Collab QE PBE+D3 training slabs
│   ├── dft_val_si_graphene.extxyz          # 5 strictly held-out QE PBE+D3 validation slabs
│   ├── pt_replay.extxyz                    # 20 Materials Project replay configs (pt_head check)
│   └── qe_dft_mace_ft_eval.json            # Full verified 4-model parity & geometry log
├── configs/
│   ├── mace_qe_multihead_finetune.yaml     # Multi-head MACE training config (QE E0s + replay)
│   ├── train_qe_dft.sbatch                 # Roar Collab A100 Slurm training script
│   └── submit_qe_array.slurm               # Roar Collab Quantum ESPRESSO array job script
├── scripts/
│   ├── generate_qe_inputs.py               # Builds 26 QE PBE+D3 5x5 supercell & atom inputs
│   ├── parse_qe_to_mace_extxyz.py          # Parses converged QE .out files to train/val .extxyz
│   ├── 24_plot_qe_dft_parity.py            # 24-config parity benchmark & fig30 generator
│   ├── 25_eval_qe_dft_mace_ft.py           # Full Stage-1 & Stage-2 comparative benchmark script
│   ├── build_qe_dft_updated_deck.py        # Reproduces the 7-slide editorial PPTX deck
│   └── utils.py                            # Shared constants & plotting helpers
├── figs/                                   # Key summary, potential, knock-on & benchmark figures
└── docs/
    ├── project_summary_2page.pdf           # Compiled 2-page LaTeX hackathon report
    ├── project_summary_2page.tex           # LaTeX source
    ├── project_summary_2page.md            # Markdown report
    ├── Challenge_2_2_QE_DFT_MACE_Deck.pptx # 7-slide presentation deck with speaker notes
    └── presentation_script.md              # ~2-minute spoken presentation script & Q&A notes
```

---

## Scope & Limitations
- **Masked Regions (18.6%):** Voids and amorphous Si are masked in the original STEM detections; we counter selection bias via Monte Carlo mask normalization of $g(r)$ and explicit pore-edge (`Si–C₂`, `4-vac Si–Si`) motifs.
- **Spin-Polarized Pore Edges:** Local MLIPs do not explicitly take electron spin as an input feature; spin-polarized (`1.13–2.23 μ_B`) QE PBE+D3 edge structures were therefore included directly in Stage-2 training.
- **Multi-Head Trade-Off:** Raising `energy_weight=20` in Stage 2 reduced QE `Default` energy error `115×` (`1,797 → 15.6 meV/at`) while nudging MPtrj `pt_head` replay forces moderately (`684.8 → 976.1 meV/Å` on `pt_replay`) without catastrophic forgetting.

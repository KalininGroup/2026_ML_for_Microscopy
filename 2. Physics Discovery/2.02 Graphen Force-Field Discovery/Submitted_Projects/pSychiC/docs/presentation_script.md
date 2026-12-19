# Presentation Script — Team pSychiC forcefield (~2 Minutes Total)
**Deck:** `presentation_qe_dft/Challenge_2_2_QE_DFT_MACE_Deck.pptx` (7 Slides)  
**Presenter:** Nikhil Komalla (`nxk5431@psu.edu`) | **Pacing:** ~320 spoken words (~160 WPM = **~2:00**)

| Slide | Timestamp | Title / Focus | Target Length |
|---|---|---|---|
| **Slide 1** | `0:00 – 0:15` | Cover: Challenge 2.2 Goal & Headline Stage-2 Results | ~40 words |
| **Slide 2** | `0:15 – 0:32` | Recalibrating 8.01 nm & Recovering 71 Hidden Carbons | ~45 words |
| **Slide 3** | `0:32 – 0:51` | Why 300 K Fails, Morse vs. Harmonic & Drift-Free Dynamics | ~50 words |
| **Slide 4** | `0:51 – 1:09` | 3D Buckling & Stage-2 Epoch 143 Equilibrium Geometry | ~45 words |
| **Slide 5** | `1:09 – 1:26` | Stone–Wales 5–7 Rings & 100 keV Knock-On Hops (12.4 pA) | ~45 words |
| **Slide 6** | `1:26 – 1:46` | 26 QE PBE+D3 DFT Benchmarks & Multi-Head MACE Progression | ~50 words |
| **Slide 7** | `1:46 – 2:03` | Complete 50-Frame Match & 4 Independent Validations | ~45 words |

---

## Word-for-Word Spoken Script

### Slide 1 — Cover (`0:00 – 0:15`)
> "Hi, I'm Nikhil Komalla from team **pSychiC forcefield**. In Challenge 2.2, we start from a 50-frame HAADF-STEM video of silicon-doped graphene—2D coordinates only, no heights, forces, or energies—and recover the full 3D force field validated directly against Quantum ESPRESSO DFT."

### Slide 2 — What the 50-Frame Movie Actually Measures (`0:15 – 0:32`)
> "First, we fixed two experimental artifacts in the raw data. Calibrating with the graphene lattice shrinks the mislabeled 16-nanometer scale to **8.01 nanometers**, giving a **1.415-angstrom** C–C bond. Next, subtracting bright silicon glare uncovered **71 hidden third carbon neighbors**, sharpening Si–C₃ to **1.542 angstroms**."

### Slide 3 — Interaction Laws & Why Naive Boltzmann Breaks (`0:32 – 0:51`)
> "Naive 300-kelvin Boltzmann inversion fails here—because a **33.5-second exposure** averages out ~10¹⁴ fast vibrations, leaving measurement blur in charge. Instead, radial MLE selects asymmetric **Morse** for soft Si–C bonds and **Harmonic** for stiff C–C, while frame-to-frame bond changes cancel drift and recover the true **43.2 eV/Å²** graphene stiffness."

### Slide 4 — Silicon Buckles Out of Plane (`0:51 – 1:09`)
> "To recover the hidden third dimension, both pure-data 3D Inverse Monte Carlo and neural MLIPs show silicon buckling ~0.7 to 0.9 angstroms out of plane. After Stage-2 QE fine-tuning, our Epoch-143 model restores C–C to **1.429 angstroms**, matches PBE Si–C₃ at **1.610**, and nails the **1.905-angstrom** Si–Si dimers."

### Slide 5 — Strained 5–7 Rings & 100 keV Knock-On Hops (`1:09 – 1:26`)
> "Why are experimental Si bond angles so broad? Six-motif Maximum Entropy reveals **~58% Stone–Wales 5–7 rings** alongside 36% Si–C₃ under beam excitation. Meanwhile, 100-keV electron hits transfer up to 20 eV to carbon—clearing our **2.2-eV flip** and **12-eV bond-swap** thresholds to drive all 209 observed hops at **12.4 picoamps**."

### Slide 6 — Fresh QE PBE+D3 MACE-FT Benchmark (`1:26 – 1:46`)
> "Next, we ran **26 Quantum ESPRESSO DFT benchmarks** across all six motifs. On strictly held-out DFT structures, two-stage multi-head fine-tuning cut force errors **4.1×** over zero-shot MACE-MP-0 to **227 meV/Å**, dropped raw unseen energy error **115×** down to **15.6 meV/atom**, and slashed spin-polarized pore-edge Si force errors **14.7×**—while keeping crystal replay active."

### Slide 7 — Full 50-Frame Match & Independent Validation (`1:46 – 2:03`)
> "Put together, our physics-forward model matches all four distance and angle distributions across all 50 STEM frames well inside the **0.065-angstrom** localization noise floor—validated independently by bond dynamics, raw electron-scattering pixels, 3D-IMC, and 26 Quantum ESPRESSO DFT benchmarks. Thank you."

---

## Quick Judge Q&A Cheat Sheet
1. **Why use two different pair laws (Morse for Si–C, Harmonic for C–C) on Slide 3?**  
   Ultra-stiff C–C bonds sit at a symmetric noise-dominated minimum where Harmonic fits best; softer, buckling Si–C bonds skew toward longer projected distances, which Morse captures cleanly (`ΔAIC > 300` over Lennard-Jones 12-6). Both share Stillinger–Weber 3-body angle terms (`118.9°` / `109.3°`).
2. **Why did you do Stage 1 (Ep 59) and Stage 2 (Ep 143) multi-head MACE fine-tuning?**  
   Stage 1 (`forces_weight=50`) locked force derivatives first (`933 → 227 meV/Å`) while leaving an `E0` offset (`1,797 meV/at`). Stage 2 raised `energy_weight=20`, cutting raw unseen energy `115×` to **`15.6 meV/at`** (`3.45 meV/at` linear-shifted, beating `MatterSim-1M` `8.5`) and restoring `1.429 Å` C–C equilibrium—while the `pt_head` replay branch kept bulk crystal bonding intact without catastrophic forgetting.
3. **What is your main limitation & next step?**  
   `18.6%` of each frame is masked voids/amorphous Si (handled via mask-corrected `g(r)` and `Si–C₂`/`Si–Si` pore motifs), and local MLIPs lack explicit spin descriptors—so including spin-polarized QE edge calculations (`1.13–2.23 μ_B`) directly in Stage-2 training was essential.

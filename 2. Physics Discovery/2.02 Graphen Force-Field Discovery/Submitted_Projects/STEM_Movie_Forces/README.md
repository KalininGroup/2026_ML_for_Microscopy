# Challenge 2.2 · Reading forces from a STEM movie: Si in graphene

Microscopy Hackathon 3 (Dec 2026). Data: 50-frame HAADF-STEM movie of Si-doped graphene with atom coordinates and C/Si labels (challenge 2.2 folder of the hackathon repo).

**Why.** An electron beam can move a single Si atom in graphene one site at a time, a route to placing dopants atom by atom. Planning that needs a force law that predicts each electron hit. The movie shows positions every 33 s, not forces.

**Results.**
1. **Force law.** Two ML potentials (MACE-MP-0, CHGNet) give Si–C r₀ = 1.79 Å, k = 24 eV/Å² (about two thirds as stiff as C–C) and reproduce the Si–C/C–C ratio seen in the STEM image within 1% (xTB and classical potentials miss by 2–4%). Near holes the law changes: bare edges halve the stiffness, H on the edges restores part.
2. **Prediction.** In MACE beam-kick MD at a real 0.9 nm hole, the edge C bonded to Si is the weakest point (13.4–13.8 eV, before the energy that moves Si). This predicts 1.7–1.9× faster edge loss next to Si; the movie shows 1.64× (95% CI 1.41–1.90), a quantity not used to build the model.
3. **Correcting the ML with STEM.** MACE flattens Si next to a hole; STEM shows it stays puckered. One STEM-fitted term on top of MACE (Δ-learning, `dmace/`) cuts the error next to holes from 15% to 7% (5% if the edges carry H, which STEM cannot see), with the lattice unchanged. A classical potential tuned the same way (`refit/`) gives the same physics: Si prefers a near-tetrahedral angle.
4. **Checks.** Every model misses the first C ring around Si by ~3%; simulated HAADF images rule out the microscope as the cause. MACE matches published DFT kick thresholds in the perfect sheet but misses the recapture (our PBE: 0.7 eV too weak). A training-free image tool (`tool/`) reproduces the bond ratio from raw images and finds Si in 129 of 130 frames of an independent 60 kV data set.

Data: Kalinin, Dyck, Jesse, Ziatdinov, Sci. Adv. 7, eabd5084 (2021); raw data Zenodo doi:10.5281/zenodo.4279127 (CC BY 4.0). Nion UltraSTEM 200, 100 kV, ~20 pA, 33.5 s/frame, 4.2×10⁹ e/frame; four holes were drilled with the beam before recording. The original study used GMM and (rotationally invariant) VAEs; it measured no bond lengths and tested no force fields.

## Pipeline

| Step | Script | Output | What it does |
|---|---|---|---|
| 1 | `a0_correct.py` | `scale.json`, `distortion.json`, `coords_corrected.npy` | Scale from C–C (0.142 nm), scan-distortion fit |
| 2 | `a2.py` | `a2.json` | Projected Si–C / C–C ratio, each bond normalised by the local C–C of the same direction |
| 3 | `a3.py` | `a3_profile_3fold.json` | C–C strain vs distance from interior 3-fold Si |
| 4 | `d1_track.py` | `si_sites.json`, `si_moves.json` | Si descriptors per frame; frame-to-frame tracking |
| 5 | `d2_cluster.py` | `si_classes.json` | Unsupervised Si classes: Gaussian mixture, k chosen by BIC (6) |
| 6 | `d3_dynamics.py` | `si_dynamics.json` | Motion and transitions per class |
| 7 | `notebooks/g22_mlip_v1.ipynb` (Colab GPU) | `g22_v1_results.json` | MACE-MP-0 and CHGNet: relax, metrics, bond-stretch scans |
| 8 | `run_tersoff.py`, `run_tersoff_ur.py` | `tersoff_results.json` | Same structures and metrics with Tersoff 1989 and Erhart–Albe 2005 |
| 9 | `run_xtb.py` | `xtb_results.json` | Same with GFN2-xTB (tblite) |
| 10 | `imaging_bias.py`, `imaging_sens.py` | `imaging_bias.json`, printed table | Render relaxed structure as HAADF image, re-detect atoms, re-measure |
| 11 | `law.py` | `law_table.json`, `figures/g22_law.png` | Morse fit → interaction-law table |
| 12 | `notebooks/g22_v3_dynamics.ipynb` (Colab T4, float32, ~40 min) | `g22_v3_results.json`, `figures/g22_v3.png` | Beam kicks (12–20 eV) on C next to Si; 300 K MD |
| – | `fig_g22.py`, `fig_dyn.py`, `fig_imaging.py` | `figures/` | Figures |

`local_runner.py` reuses the structure-building and metric code from the Colab notebook so local and Colab methods are identical.

## Run

```bash
pip install -r requirements.txt
# copy 3DStack13-1-exp.npy and 3DStack13-1-coord.npy into data/
./run_all.sh
```

Outputs go to `work/`; compare with the saved copies in `results/`. Steps 1–6 and 11 run in about a minute on a laptop and reproduce `results/` exactly (checked from a clean copy). Classical potentials take minutes; GFN2-xTB about an hour on 2 cores. MACE/CHGNet steps run on Google Colab (free GPU is enough); their saved output is in `results/g22_v1_results.json`.

`figures/g22_data_overview.png` was made interactively for the slides and has no script.

## Key numbers

| | Data | MACE | CHGNet | xTB | Tersoff | Erhart–Albe |
|---|---|---|---|---|---|---|
| Projected Si–C / C–C (3-fold Si) | 1.105 ± 0.008 | 1.108 | 1.096 | 1.132 | 1.084 | 1.148 |
| First-ring C–C change (projected) | +0.9% | −3.2% | ~−3% | ~−3% | ~−3% | ~−3% |

| Law (Morse fit) | Si–C r₀ (Å) | Si–C k (eV/Å²) | C–C r₀ (Å) | C–C k (eV/Å²) |
|---|---|---|---|---|
| ML mean ± spread | 1.791 ± 0.008 | 24.3 ± 1.2 | 1.431 ± 0.001 | 37.4 ± 0.1 |

## Dynamics (MACE, kick on the C next to Si, perpendicular, 600 fs)

| Direction | MACE | DFT-MD (Susi et al. 2014) |
|---|---|---|
| Toward Si | returns ≤ 14.0 eV; bond inversion 14.5 eV; C escapes for good at ≥ 15 eV (15–16.5 eV re-run to 1500 fs: C > 20 Å away, beyond the 6 Å model cutoff) | inversion from 14.625 eV; C mostly recaptured up to 16.75 eV |
| Away from Si | returns ≤ 16 eV; ejected ≥ 17 eV | knock-on from 16.875 eV |

At 300 K, Si–C bonds fluctuate 4.4 pm rms vs 2.9 pm for C–C (stiffness ratio 0.45 from fluctuations; 0.62–0.68 from static scans).

## Tool: STEM images in, force-field check out (`tool/`)

```bash
python tool/g22pipe.py STACK.npy|.tif|folder --out report_dir     # writes report.json, report.png, atoms.npy
```

No training. Steps: lattice period from the FFT (zero-padded) → atoms from a tile-wise Bragg-filtered image (tiles of ~14 C–C bonds, so distortion that varies across the field is followed) → lattice mask (no holes, no contamination) → dopants as atom-sized bright spots whose surrounding ring is not contaminated → projected Si–C / C–C for 3-fold Si (`measure.py`, same local-reference method as `a2.py`) → comparison with `theory_si.json` → dopant moves between frames. 50 frames of 512² px take 26 s on a laptop CPU.

| Test | Result |
|---|---|
| 2.2 movie vs supplied coordinates (`src/val_atomfind.py`, `results/val_atomfind.json`) | atoms: recall 0.86, precision 0.78, position difference 1.2 px (≈ the frame-to-frame jitter of the supplied coordinates); Si: precision 0.90, recall 0.60 (Si next to contamination is skipped on purpose) |
| Si–C ratio from images only (`results/tool_report_2p2.json`) | 1.107 ± 0.014 (89 sites) vs 1.111 ± 0.007 from the supplied coordinates with the same function |
| Independent data: Roccapriore, Zenodo 2024, doi:10.5281/zenodo.10626248 (CC BY 4.0), 60 kV MAADF, 3 nm field, `greedyratesv5.zip` (`tool/validate_zenodo.py`, `results/zenodo_validation.json`) | Si found in 129 of 130 frames, median 0.09 C–C bonds from the Si marker in the dataset's label images; jump/no-jump calls agree in 97.5% of 120 steps (58 vs 61 jumps) |

Limits of the tool: graphene with heavier dopants only; force-field values are precomputed for Si only (other dopants need new MACE runs); at the low dose of the Zenodo data the bond ratio is too noisy (±5% per stack) to rank force fields; the nominal 3.0 nm field of that data disagrees with the lattice period by ~14%, so we use the lattice for scale. Data are not redistributed here; download them from Zenodo.

## Hole edges (`edge/`)

The beam-drilled holes are where the movie changes most, so we tested the models there too. Run from the `work/` folder after steps 1–6.

| Script | Output (`results/edge/`) | What it does |
|---|---|---|
| `e3_edge.py 5`, `e3_check.py` | `e3_edge_K5.json`, `e3_check.json` | Data: edge C bonded to Si is lost 1.55× more often within 5 frames (175/530 vs 1642/7698, Fisher p = 2×10⁻⁹); detection blinks are equal (15% vs 16%) |
| `e4_data.py` | `e4_data.json` | Data: edge-Si shape (two nearest C, local C–C reference): Si–C/C–C 1.20 ± 0.01 seen from above, C–Si–C 106° (167 clear 2-fold Si × frames) |
| `e5_models.py <model> [H]` | `e5_<model>[_H].json` | Si on a bare or H-terminated zigzag/armchair ribbon edge, relaxed; same metrics |
| `e6_removal.py <model> [H]` | `e6_<model>[_H].json` | Energy to remove the edge C bonded to Si minus that for an edge C far from Si (same ribbon); unrelaxed (sudden) and relaxed |
| `e8_dist_hole.py [MINC]` | `e8_dist_hole_MINC{4,6,10}.json` | Data: lattice-Si Si–C/C–C and first ring vs distance to the nearest hole (edge atoms in groups ≥ MINC). No trend (Spearman −0.09, p = 0.29); first ring +0.9% both < 2 bonds (n = 29) and > 6 bonds (n = 95) from a hole |
| `e9_hole.py <model>` | `e9_<model>.json` | A real hole: 8×8 cell, ~0.9 nm hole (25 atoms out), bare. Si on the edge (geometry + removal of its edge neighbour) and Si one row in (removal of the edge C bonded to it). Tersoff fails here (ASE calculator error) |
| `fig_hole.py` | `figures/g22_hole_models.png` | STEM crop of a Si at a hole edge (frame 22) next to the relaxed MACE hole models; atoms picked with the same rules as `e9_hole.py` (relaxed structures in `results/edge/hole_*.xyz`) |
| `../notebooks/g22_hole_kicks.ipynb` (Colab T4, ~1–1.5 h; built by `notebooks/make_nb.py`) | `g22_hole_kicks.json` | MACE beam kicks (perpendicular, 0 K, 400 fs) on the edge C bonded to Si and two far edge C in the hole models; bisection 10–22 eV to 0.25 eV gives each knock-on threshold. Results in `results/edge/g22_hole_kicks.json` (see below) |
| `e7_xsec.py` | `e7_xsec.json` | McKinley–Feshbach (100 keV, C) turns the two loss rates into displacement thresholds: 16.3 vs 17.5 eV, gap −1.3 eV (−0.4 to −2.2 eV for a 4–16 nm field) |
| `fig_edge.py` | `figures/g22_edge.png` | Figure |

Models: MACE, CHGNet, xTB, EA, Tersoff (`H` for MACE, CHGNet, xTB only). All run on a CPU in minutes (`pip install mace-torch chgnet`).

| Removal-energy gap, edge C next to Si vs far (eV, unrelaxed) | bare zigzag | bare armchair | H zigzag | H armchair |
|---|---|---|---|---|
| MACE-MP-0 | −2.17 | −2.30 | −2.31 | −2.67 |
| CHGNet | −2.03 | −1.97 | −2.36 | −2.68 |
| GFN2-xTB | −2.12 | −4.50 | −2.79 | −2.64 |
| Erhart–Albe | −0.94 | −1.50 | – | – |
| Tersoff | −1.29 | failed | – | – |
| **Data (threshold gap)** | **−1.3 (−0.4 to −2.2)** | | | |

Edge-Si shape gives no clean test: with bare edges the ML potentials give 1.26–1.28 (data 1.20) and classical potentials fit; with H-terminated edges (H is invisible in STEM) MACE and CHGNet give 1.17–1.22. In the ribbons the ML gap (−2.0 to −2.7 eV) looked about twice the data, but in the real hole it ranges from −3.9 to +0.4 eV with the site and with relaxation, so the data (an average over sites) cannot rank the models; that needs MD kicks at a real hole. Removal energy is also not the displacement threshold.

**MD kicks at the real hole (MACE, Colab T4, 15 min):**

| Knock-on threshold (eV) | edge C bonded to Si | far edge C 1 | far edge C 2 | gap | predicted loss ratio per frame (McKinley–Feshbach, 100 kV) |
|---|---|---|---|---|---|
| Si on the edge | 13.75 | 14.88 | 16.75 | −2.07 | 1.72 |
| Si one row in | 13.38 | 16.75 | 14.88 | −2.44 | 1.88 |
| **Data** | | | | ~−1.3 (field-dependent) | **1.64 (95% CI 1.41–1.90)** |

The ratio comparison needs no dose or field of view, so it is the cleaner test: MACE's 1.7–1.9× lies inside the data's interval. For comparison, DFT-MD for a Si adatom at an armchair edge (80 kV) gave a 2.8 eV lower threshold (Wang et al., Nano Lett. 14, 450, 2014). The two far edge C differ by 1.9 eV, so the edge site matters as much as the Si.

| 0.9 nm hole, gap (eV) unrelaxed / relaxed | Si on edge | Si one row in | edge-Si Si–C/C–C |
|---|---|---|---|
| MACE-MP-0 | +0.43 / -2.22 | -3.88 / -0.74 | 1.28 |
| CHGNet | +0.24 / -2.40 | -3.55 / -0.19 | 1.31 |
| GFN2-xTB | -3.09 / -3.55 | -2.06 / -1.67 | 1.23 |
| Erhart–Albe | -1.05 / -1.30 | -0.96 / -1.08 | 1.20 |
| Data | −1.3 (−0.4 to −2.2) | | 1.20 ± 0.02 |


## Our own DFT check (`dft/`, Colab)

Why does MACE lose the C that DFT recaptures? We pulled the C next to Si straight out on the Si side (rigid: every other atom fixed at the MACE-relaxed positions) and compared energies.

- Setup: 5×5 graphene + 1 Si (50 atoms), PBE, spin-polarised, Quantum ESPRESSO 7.6 (conda-forge), pslibrary 1.0.0 PAW/US, 40/320 Ry, k 3×3×1, 24 Å vacuum. `dft/g22_qe_both.ipynb` (Colab, 12 vCPU; one point 12–28 min), built by `dft/make_nbs.py` from `dft/common.py`.
- Result (`results/qe_pull_pbe.json`, `figures/g22_pull.png` by `dft/fig_pull.py`): PBE vs MACE (eV) at 1–5 Å: 6.04/5.34, 9.01/9.42, 10.58/10.53, 11.60/11.07, 11.86/11.16. At 5 Å MACE is 0.7 eV lower, and from 4 to 5 Å PBE still rises 0.26 eV while MACE rises 0.09 eV (flat beyond its 6 Å cutoff). MACE's Si lets go of the C too early, consistent with the escape in the kick MD.
- Not done: 6 Å (SCF did not converge), 8 Å, PBE relaxation.

## The law in four Si environments (`env/`)

Same analysis as slides 5–6 (projected Si–C/C–C vs data; Morse law of one Si–C bond from a relaxed bond-stretch scan) for Si in four environments. Data: `env/data_env.py` (GMM classes, local C–C reference; Si next to a hole from `edge/e8_dist_hole.py`, 0–2 bonds). Models: `env/env_models.py <model>` (6×6 cell; hole = the 0.9 nm hole rule, bare edges), figure `env/fig_env.py` → `figures/g22_env_law.png`. GFN2-xTB ran on Colab with the corrected lattice constant (below).

| Environment | Data Si–C/C–C | MACE-MP-0 ratio; r₀ (Å), k (eV/Å²) | CHGNet ratio; r₀ (Å), k (eV/Å²) | Erhart–Albe ratio; r₀ (Å), k (eV/Å²) | Tersoff ratio; r₀ (Å), k (eV/Å²) |
|---|---|---|---|---|---|
| lattice Si–C₃ | 1.102 ± 0.007 | 1.107; 1.794, 22 | 1.094; 1.787, 23 | 1.150; 1.785, 33 | 1.085; 1.773, 32 |
| 3-fold Si next to a hole | 1.087 ± 0.016 | 1.254; 1.840, 12 | 1.240; 1.797, 18 | 1.178; 1.808, 27 | 1.141; 1.823, 25 |
| bonded Si pair | 1.117 ± 0.014 | 1.008; 1.825, 19 | 0.994; 1.813, 21 | 1.036; 1.826, 28 | 0.980; 1.804, 28 |
| 2-fold Si on a hole edge | 1.167 ± 0.013 | 1.270; 1.828, 16 | 1.249; 1.800, 17 | 1.183; 1.827, 25 | 1.175; 1.836, 22 |

Bonded Si pair, Si–Si seen from above (/C–C): data 1.486; MACE 1.593, CHGNet 1.514, Erhart–Albe 1.489, Tersoff 1.483. Si–Si law r₀/k: MACE 2.28 Å/9 eV/Å², CHGNet 2.17/11, Erhart–Albe 2.20/19, Tersoff 2.17/22. Both Si buckled to the same side is lower than opposite sides in every model tested (`env/env_pair.py`: +0.37 to +0.69 eV).

GFN2-xTB (Colab, `lift/g22_xtb_env_v2.ipynb`, a = 2.4498 Å from the 8×8 supercell fit; `results/env/env_xTB.json`), ratio; r₀ (Å), k (eV/Å²): lattice Si–C₃ 1.136; 1.810, 33; 3-fold Si next to a hole 1.310; 1.885, 22; bonded Si pair 0.993; 1.852, 26; 2-fold Si on a hole edge 1.344; 1.885, 17. Si–Si: 1.586; law 2.25 Å, 21 eV/Å². Its lattice value (1.136) matches slide 5 (1.132). Near holes xTB, like the ML potentials, makes Si–C 12–20% too long, while the classical potentials come closer: the methods built on quantum mechanics agree with each other there but not with the data, which suggested edges that are not bare; with H (below) the gap shrinks but does not close.

**Hole edges with H** (`env/env_H.py <model>`; every 2-fold edge atom gets one H, C–H 1.09 Å, Si–H 1.48 Å; two starting Si heights, lower energy kept; open symbols in `figures/g22_env_law.png`; GFN2-xTB with `lift/g22_xtb_H.ipynb` on Colab):

| | data | MACE bare → H | CHGNet bare → H | GFN2-xTB bare → H |
|---|---|---|---|---|
| Si next to a hole: Si–C/C–C | 1.087 | 1.254 → 1.189 | 1.240 → 1.183 | 1.310 → 1.210 |
| 2-fold edge Si: Si–C/C–C | 1.167 | 1.270 → 1.241 | 1.249 → 1.220 | 1.344 → 1.218 |
| Si next to a hole: k (eV/Å²) | | 12 → 17 (lattice 22) | 18 → 24 (lattice 23) | 22 → 30 (lattice 33) |
| 2-fold edge Si: k (eV/Å²) | | 16 → 22 (lattice 22) | 17 → 21 (lattice 23) | 17 → 31 (lattice 33) |

H removes most of the softening and 30–70% of the excess length, but all three stay 4–11% long; edge chemistry explains part of the gap, not all of it.

Every model softens the Si–C bond by 20–50% next to a bare hole (much less with H), so one pair law does not fit all Si sites. ML potentials fit lattice Si but make Si next to holes ~15% too long (the Si stays nearly flat); classical potentials come closer there. All models make bonded Si pairs 7–12% short. Note the edge-Si data value here (1.167, all C within 1.4 bonds) uses the same rule as the other rows; `edge/e4_data.py` (two nearest C, clear 2-fold subset) gives 1.20.

## The STEM movie in 3-D (`lift/`, `movie3d/`)

Each STEM atom keeps its measured x, y; only the heights are relaxed with a force field. Whole frames (all 50, ~2,000 atoms) with MACE-MP-0 on a Colab GPU (`lift/partC.py`, 400 FIRE steps, frame border held flat) → `figures/g22_stem_3d.gif` / `g22_stem_3d.mp4` (`movie3d/render3d.py`; points with fewer than two lattice neighbours, i.e. the scattered detections inside holes, are hidden). 2 nm patches around 10 Si per environment (`lift/make_patches.py`, `lift/lift.py`, outer ring > 7.5 Å held flat) with CHGNet, Erhart–Albe and Tersoff → `results/lift/lift_summary.json`.

| Lattice Si at the measured positions | CHGNet | Erhart–Albe | Tersoff | MACE (3 patches) |
|---|---|---|---|---|
| Si height (Å) | 0.71 | 0.57 | 0.51 | 0.84 |
| 3-D Si–C (Å) | 1.78 | 1.77 | 1.76 | 1.82 |

Relaxed models put this Si 1.3–1.4 Å out of the sheet; at the measured positions it sits at 0.5–0.8 Å. The in-plane force left on the Si site relative to ordinary C (`F_ratio`) cannot rank the models: position noise leaves ~5 eV/Å on ordinary C and the 95% intervals overlap (0.4–1.6). Heights are inferred, not measured. Notes: the whole-frame MACE run is under-relaxed (27% of Si still at their 1.0 Å start) and shows long ripples that partly come from position noise, so it is a picture, not a measurement; MACE patches were too slow on our CPU (7 min each).

**The first GFN2-xTB Colab run (`results/env/env_xTB_colab.json`, `results/lift/lift_xTB.json`) is not used:** its lattice constant came out 2.593 Å, most likely because the two-atom graphene cell was evaluated at the Γ point only (tblite has no k-point sampling), so every xTB structure there is stretched by ~5% and the Si goes flat. The earlier xTB numbers (slide 5) came from a supercell and are unaffected; the environment run was repeated with that lattice constant (`env_xTB.json`).

## Validation

- Projected Si–C ratio vs our own corrected data (n = 696 bonds).
- 3-D Si–C vs published DFT (1.74 Å) and 3-D tilt tomography (1.68 ± 0.07 Å, arXiv:1809.08946).
- Beam-kick thresholds vs DFT-MD: Si–C bond inversion 14.6 eV, knock-on 16.9 eV (Susi et al., PRL 113, 115501, 2014).
- Our PBE pull-off of the C next to Si (Quantum ESPRESSO): MACE 0.7 eV too weak at 5 Å.
- Hole edges: C-loss ratio per frame (1.64×) vs MACE kick-MD thresholds at a real hole through McKinley–Feshbach (1.7–1.9×); Wang et al. 2014 DFT-MD.
- Imaging cannot explain the first-ring mismatch: every simulated setting (Si/C brightness 6.5–30, probe tail 0–0.3) gives a shorter first ring (−1.9% to −13.9%), while the data show +0.9%.

## Limits

2-D projection only (Si height and 3-D bonds come from models). Frames are ~33 s, so fast motion is averaged. Electron dose (4.2×10⁹ electrons per frame, Kalinin et al. 2021) is turned into cross-sections only for edge C loss, and depends on the field of view (we use ~8 nm). Removal energy is not the displacement threshold. Kicks are perpendicular only; the DFT paper does not state the kick side. The imaging model adds about ±1.4% systematic error to the Si–C ratio.

## Credits

Potential files in `potentials/` are from the LAMMPS distribution (`potentials/SiC.tersoff`, `SiC.erhart-albe.tersoff`; GPL-2.0). MACE-MP-0 (Batatia et al.), CHGNet (Deng et al.), GFN2-xTB via tblite (Grimme group), ASE.

## MD movie (`md/`)

`md/render.py` turns three MACE trajectories (`md/*.extxyz`, saved in Colab: C next to Si kicked toward the Si side with 14.0, 14.5 and 15.0 eV, 600 fs, one frame per 5 fs) into `figures/g22_md_kicks.gif` / `.mp4`: C returns, Si–C bond inversion (seen from above as a one-site Si jump), and C escape. `md/fig_outcomes.py` draws `figures/g22_v3_outcomes.png` from `results/g22_v3_results.json`. Run both from a folder holding `in/returns.extxyz`, `in/inversion.extxyz`, `in/escape.extxyz` (for `render.py`) or `g22_v3_results.json` (for `fig_outcomes.py`).

## Correcting the ML potential with STEM: MACE + Δ (`dmace/`)

Next to a hole MACE lets the 3-fold Si flatten (height 0.30 Å, one C–Si–C angle 143°), so its Si–C looks 15% too long in projection; STEM shows a ratio below the lattice value, i.e. Si stays puckered. We added one STEM-fitted term on top of MACE (Δ-learning):

E_Δ = K Σ_(3-fold Si) Σ_(C pairs) f(r_ij) f(r_ik) (cos θ_jik − c0)², with c0 = cos 98.7° (MACE's own lattice angle, so the lattice is untouched), K = 10 eV, smooth cutoff 2.1–2.4 Å. Forces by autograd (`dmace/dmace.py`, `python dmace/dmace.py <lattice|inner|edge|pair> K c0`).

| Si site (STEM Si–C/C–C) | MACE | MACE + Δ | MACE + Δ, H on hole edges |
|---|---|---|---|
| Lattice (1.102 ± 0.007) | 1.107 | 1.107 | (no hole) |
| One row from a hole (1.087 ± 0.016) | 1.254 (+15.3%) | 1.167 (+7.4%) | 1.137 (+4.6%) |
| Hole edge, 2-fold (1.167 ± 0.013) | 1.270 | 1.270 (term not applied) | 1.241 |
| Bonded Si pair (1.117 ± 0.014) | 1.008 | 1.012 | (no hole) |

H runs start from `env/hole_H_MACE_*.xyz` (`dmace/dmace_H.py`). MACE + H alone gives 1.189 next to the hole. Si pairs: MACE puts both Si on the same side (0.37 eV below opposite sides); opposite sides would give 1.150 (+3%), so the data may contain beam-flipped pairs; we did not test this further.

Lattice Si–C law with the correction: r0 1.784 Å, k 24.6 eV/Å² (`dmace/kscan.py`). K was chosen on the near-hole site (K = 4, 10, 25 give 1.188, 1.167, 1.156: the angle term alone saturates near +6%), so this is a demonstration of the loop, not an independent validation. Applying the term to 2-fold edge Si made it worse (1.30 at K = 10), so edges and Si pairs need other physics (edge chemistry, opposite-side buckling). Results: `results/dmace/`.

## Cross-check: STEM-tuned classical Si–C potential (`refit/`)

We used the movie to improve a fast force field. Two numbers in the Si part of the Erhart-Albe potential were tuned: the preferred C–Si–C angle (`h` of the Si–C–C entry, −0.68 → −0.42) and the Si–C bond energy scale (A and B × 0.75). Targets: the STEM lattice Si–C/C–C ratio seen from above (1.102 ± 0.007) and the ML Si–C stiffness (k 24 eV/Å², MACE/CHGNet mean). The tuned file is `refit/SiC.erhart-albe.STEM.tersoff`.

```bash
python refit/refit.py 1.0 0.75 -0.42 k     # lattice ratio, Si height, Si–C r0 and k
python refit/env_refit.py                  # same four environments as env/env_models.py -> env/env_EA_STEM.json
```

| Si site (STEM Si–C/C–C) | MACE | CHGNet | Erhart-Albe | EA, STEM-tuned |
|---|---|---|---|---|
| Lattice, used for the fit (1.102 ± 0.007) | 1.108 | 1.094 | 1.150 | 1.101 |
| Hole edge, 2-fold, not fitted (1.167 ± 0.013) | 1.270 | 1.249 | 1.183 | 1.164 |
| One row from a hole, not fitted (1.087 ± 0.016) | 1.254 | 1.240 | 1.178 | 1.132 |
| Bonded Si pair, not fitted (1.117 ± 0.014) | 1.009 | 0.994 | 1.036 | 0.988 |

Tuned Si–C law in the lattice: r0 1.793 Å, k 24.8 eV/Å². Preferred C–Si–C angle 115° (was 133°). Limits: two parameters only, bare (not H-terminated) hole models, and no model reproduces the bonded Si pair (likely opposite-side buckling in the data). We did not try to correct MACE itself: our only DFT data (one pull-off curve, no far-from-Si control) cannot separate a Si–C error from a general C-removal error.

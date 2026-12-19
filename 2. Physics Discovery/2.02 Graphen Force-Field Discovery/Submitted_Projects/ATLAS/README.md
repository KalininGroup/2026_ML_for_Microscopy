# ATLAS: a Si–C force law for Si-doped graphene, tested against 50 STEM frames

**ML for Microscopy Hackathon 3 · Challenge 2.2 (Graphene Force-Field Discovery) · Team ATLAS**

> **Video (2:53):** [youtu.be/z10T6Nuj9ec](https://youtu.be/z10T6Nuj9ec) · channel [youtube.com/@ATLASMLforMicroscopy](https://www.youtube.com/@ATLASMLforMicroscopy)
>
> | Document | Links |
> |---|---|
> | **Write-up (2 pages)** | [Google Doc](https://docs.google.com/document/d/1SjthY2TN0YeC6UDwawRflvVUOjAkZr25Yi5x0cEs0Hk/edit) · [PDF](https://drive.google.com/file/d/1QOi7pYvaTvaLnLfY4sLIV3kIQuWoYr8h/view) |
> | S1 Extended write-up | [Google Doc](https://docs.google.com/document/d/1WLRUpxjjZOVmTU9b9YVwl0nRo2dJhg9DXebgDEpLYzY/edit) |
> | S2 Model vs experiment, final figure | [`docs/validation_hanan/`](docs/validation_hanan/) |
> | S3 How we used Valency | [PDF](https://drive.google.com/file/d/1xK6_JQ-15Q0vUMFzXkJyXnkKnIShO1ql/view) |
> | S4 How we used Claude | [PDF](https://drive.google.com/file/d/1pzl5xtz3xXZp7MK7e0FPPKVujc8BjSKS/view) |
> | S5 Literature by topic | [Google Doc](https://docs.google.com/document/d/17-bWdJkhTpTcy-AnPsfV-ag1FGkWQAIlajLHVsDxO5I/edit) · [PDF](https://drive.google.com/file/d/1VPjkN4Av3AYyj9GZfN8uJUeOlfgOLT3b/view) |
> | S6 NequIP models, training data and configs (Juan Pablo González Rojas) | [Drive folder](https://drive.google.com/drive/folders/1O7bqKfva5qjeKXCRIYw0lgE6MGBH0QMk) |

## The question in one paragraph

The organizers give 50 STEM frames of Si-doped graphene with atom positions assigned by their machine-learning model. The goal is a Si–C interaction law that we can stand behind. The frames alone are not enough. The electron beam moves the atoms and the holes grow, so the motion is **not thermal**, and a model fitted only to the frames would learn beam damage. Our approach goes the other way. We get the interaction from first principles (DFT and a machine-learned potential trained on DFT) and use the frames as an **independent test**. We limit ourselves to sites where the physics is clean: an isolated Si bonded to three C (SiC₃), in frames 1–32.

## Key results

**1. One Si–C distance, four independent methods.** The projected Si–C distance at a clean SiC₃ site:

| Source | Projected Si–C | Si–C (3D) | Si height above its 3 C (Δz) |
|---|---|---|---|
| STEM frames, strict SiC₃ sites (n = 103 sightings, 71 tracks; median, 95 % CI 1.569–1.617 Å) | **1.593 Å** | — | — |
| STEM frames, anchor sites >5 Å from defects (n = 5) | 1.598 Å | — | — |
| DFT, Quantum ESPRESSO (PBE, 4×4) | **1.598 Å** | 1.758 Å | 0.73 Å |
| DFT, GPAW (PBE, 4×4)¹ | **1.597 Å** | 1.766 Å | 0.755 Å |
| MACE-MP-0 (universal ML potential) | 1.581 Å | 1.805 Å | 0.87 Å |
| Published PBE (arXiv 1704.08019) | 1.63 Å | 1.762 Å | 0.67 Å |

Δz is the height of the Si above its three bonded C, not above the far graphene plane. The projection uses Δz: d_proj = √(r_3D² − Δz²). ¹ Same settings as QE (a = 2.467 Å, 16 Å cell height, forces < 0.0257 eV/Å), except Marzari–Vanderbilt smearing 0.01 Ry instead of 0.02 Ry. The projected distance agrees to 0.001 Å, so no rerun was needed.

The frames agree with both DFT codes (difference 0.004–0.005 Å, well inside the ±0.024 Å confidence interval). It fixes the equilibrium geometry only. Well depth and stiffness come from DFT, phonons and EELS (point 2). It only agrees because the Si **buckles out of the plane**. A flat Si would project to 1.67 Å, and the full 3D bond to 1.76–1.80 Å. Any interaction law fitted to the 2D distances in the frames has to account for this projection.

**2. The Si–C well is stiff and anharmonic.** DFT scan of the Si moving in the plane toward one C neighbour (QE, frozen lattice, 7 points from −0.24 to +0.24 Å):

- curvature k = 38.3 eV/Å², i.e. ħω = 75.5 meV for the Si vibrating alone (an upper bound, because the neighbours are frozen). GPAW, a different code, gives 37.5–37.8 eV/Å² for the same motion.
- asymmetric well: at 0.24 Å the energy rises 1.33 eV toward the C but only 0.92 eV away from it (GPAW: 1.30 / 0.90 eV). The repulsion is steeper than the pull, so a harmonic U(r) is not enough.
- reference: vibrational EELS measures ~55 meV for this mode (Hage et al., *Science* 2020). Letting the neighbours move brings it down to the measured value. **GPAW finite-difference phonons for the same 13-atom fragment as Hage (Si + 12 C, 78 displaced calculations) give the two in-plane Si modes at 52.4 meV and 123.1 meV, against 52 meV and 124 meV for Hage's fragment** (~55 meV from EELS and full phonons). The 52.4 meV mode carries most of the Si motion (weight 0.67). See `results/gpaw_phonon/RESULT.txt`. MACE-MP-0 shows the same trend: 56.6 meV for the Si alone, 48.9 meV with its 3 C neighbours moving.

**3. Data quality matters more than model choice.** Our loader (`frametoforce`) keeps only the parts of the frames that are still crystal:

- frames 1–6 whole, frames 7–32 by patch, frames 33–50 excluded (too much damage)
- the hexagon check needs three closed 6-rings at the atom and its neighbours
- removes 252 of 970 heavy-atom sightings that overlap a C closer than 1.30 Å
- census of the heavy-atom sightings: edges of holes 30 %, SiC₃ 27 %, pairs 26 %, SiC₄ 9 %, clusters 6 %, other 1 % (n = 970). Only a minority are the clean site that a single pair potential can describe.

C–C after QC: 1.422 Å (σ = 0.069 Å, n = 16 530).

**4. Machine-learned potential, tested against a code it never saw.** We trained a NequIP ensemble (5 seeds; 319 GPAW configurations split 80/10/10, a different split per seed; held-out force RMSE 0.03–0.09 eV/Å) on GPAW energies and forces: pristine graphene, SiC₃, SiC₄, Si pair and Si adatom (each relaxed + 20 rattled snapshots), plus the SiC₃ phonon displacements, Si–C stretch scans, in-plane and out-of-plane Si scans and larger rattles. We then tested it against the QE reference, which was never used in training (`src/validation/nequip_vs_qe.py`):

| | QE (target) | NequIP, 5 seeds (range) |
|---|---|---|
| in-plane k (eV/Å²) | 38.3 | 38.9–39.1 |
| ħω, Si alone, frozen lattice (meV) | 75.5 | 76.1–76.2 |
| ΔE at 0.24 Å toward / away from the C (eV) | 1.33 / 0.92 | 1.35–1.36 / 0.94 |
| relaxed projected Si–C (Å) | 1.598 | 1.595 |
| relaxed 3D Si–C (Å) | 1.758 (GPAW 1.766) | 1.765 |
| relaxed Δz (Å) | 0.73 (GPAW 0.755) | 0.755–0.756 |

All five models agree with each other on the in-plane scan to within 0.3 % and with QE to within 2 %, and they reproduce the GPAW geometry to 0.001 Å. The residual force at the QE minimum (0.15–0.17 eV/Å) reflects the small QE–GPAW difference, not model noise. A preliminary ensemble trained without the stretched and out-of-plane data had one member that pushed the Si out of the sheet; the ensemble flagged it, and the extra data fixed it. Note that a GPAW in-plane scan is now part of the training set, so the QE comparison tests transfer between codes, not extrapolation in geometry. Results: `results/nequip_vs_qe/`.

**5. The Si–C bond curve U(r).** GPAW scan of one Si–C bond at the SiC₃ site, Si moved along the 3D bond direction (`gpaw/stretch_scan.py`, data in `results/gpaw_stretch/`):

- **relaxed** (bond length fixed, everything else relaxed; the effective bond curve): Morse fit with D free gives **r₀ = 1.766 Å, k = 24.2 eV/Å², a = 1.51 Å⁻¹** (rms 0.3 meV)
- **frozen lattice** (only the Si moves; an upper bound): k = 32.7 eV/Å²
- both curves soften on stretching and stiffen on compression (Morse-like anharmonicity, a ≈ 1.4–1.5 Å⁻¹)
- **what the scan does not give:** the well depth D. Stretching to 2.1 Å costs only 0.8 eV (relaxed), far from breaking the bond. A Morse curve with D fixed at 2.5 eV per bond does not fit: it shifts r₀ by 0.015–0.03 Å and misses points by 26–79 meV. With D free, the data prefer D ≈ 5–8 eV, but that is an extrapolation. The relaxed fit has 5 points for 4 parameters, so r₀ and k are well fixed while a and D are not. We quote r₀ and k from DFT, a as approximate, and D only as a range (5–8 eV). Note: `results/gpaw_stretch/stretch_fit_ecut612.json` holds the earlier fixed-D (2.5 eV) fits that we rejected; `gpaw/fit_stretch.py` now fits D freely by default, and the D-free numbers are in `docs/validation_hanan/`.
- the in-plane stiffness (point 2) and the bond stiffness measure different motions, so we keep them separate.

![Si–C curve and model vs experiment](docs/validation_hanan/20261217_Hanan_SiC3_Morse_Validation_v4.png)

*Left: GPAW relaxed Si–C stretch with the D-free Morse fit (r₀ = 1.766 Å, k = 24.2 eV/Å², a ≈ 1.51 Å⁻¹; D ≈ 5.3 eV is an extrapolation). Right: projected Si–C from every method; the STEM bars are 95 % confidence intervals. Figure: Hanan Absike.*

## Repository map

| Path | What it is |
|---|---|
| `src/frametoforce/` | Safe loader and quality control for the coordinate file: zones, hexagon check, overlap filter, site classification (SiC₃, SiC₄, pair, cluster, edge), tracking, anchors. Runs in about 5 s. |
| `src/validation/` | MACE-MP-0 reference: relaxation, Si–C and C–C scans, in-plane stiffness, comparison with the frames (`run_mace.py`, `scan_relaxed.py`, `data_nn.py`, `fig.py`, `compare_qe.py`). |
| `src/validation/qe/` | Quantum ESPRESSO reference: converged SiC₃ relaxation and the in-plane vibration scan, with settings and results. |
| `notebooks/literature_batch_extraction.ipynb` | Extracts Si–C numbers from 85 papers with the Claude Batch API: one row per configuration, with the location of each number in the paper. |
| `gpaw/` | GPAW (PBE) workflow (Ameyo): relaxation + 20 rattled snapshots for the five structures (pristine, SiC₃, SiC₄, Si pair, Si adatom), exported as training data for the MLIP; `phonon.py`: local phonons of the Si (Si + 12 C, finite differences); `stretch_scan.py` / `fit_stretch.py`: Si–C bond stretch (frozen and relaxed), in-plane and out-of-plane Si scans, larger rattles (0.15 / 0.25 Å). Run on Juan Pablo's cluster. |
| `src/validation/nequip_vs_qe.py` | Out-of-sample test of the NequIP potential against the QE reference (a different DFT code, never used in training): in-plane scan, relaxed geometry, forces. |
| `results/` | GPAW stretch scans and fit, GPAW phonons (`RESULT.txt`), NequIP-vs-QE: final 5-seed results (`summary_final_5_seeds.json`, `scan_final.csv`, `final_5_seeds_table.csv`), held-out test errors (`heldout_errors_all_seeds.txt`) and the failed first round (`summary_preliminary_seeds.json`). |
| `nequip/` | NequIP training set (`train_all_GPAW.xyz`, 319 GPAW configurations) and the five training configs (`config/tutorial<seed>.yaml`) (Juan Pablo). Checkpoints are in the Drive folder below. |
| NequIP models and configs | [Drive folder `model2`](https://drive.google.com/drive/folders/1O7bqKfva5qjeKXCRIYw0lgE6MGBH0QMk): `Data/train_all_GPAW.xyz` (319 configurations, split 80/10/10 per model), `config/` (YAML), `trained model/SiC-checkpoints-<seed>/best_model.ckpt` and `log<seed>.txt`, `nequip_vs_qe_extended/` results, `overall_errors/`. Compile each checkpoint with `nequip-compile` before running `src/validation/nequip_vs_qe.py`. |
| `docs/validation_hanan/` | Final figure (v4), model-versus-experiment table (geometry kept separate from stiffness), literature notes (Zhou 2012, Chen 2016), Valency and beam-damage note, literature summary. |

## Reproduce

Data: the organizers' files `3DStack13-1-exp.npy` and `3DStack13-1-coord.npy` from the [challenge repository](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/2.%20Physics%20Discovery/2.2%20Graphen%20Force-Field%20Discovery). Put them in `data/`.

```bash
# Quality control of the STEM frames (≈5 s)
cd src
python -m frametoforce.run_qc ../data/3DStack13-1-coord.npy --out ../qc_out

# MACE-MP-0 reference (CPU is fine)
pip install mace-torch ase
python validation/run_mace.py
```

QE: see `src/validation/qe/README.md`. Use QE 7.5 from conda-forge. The Ubuntu package (6.7) crashes at startup on Colab.

Dependencies: `pip install -r requirements.txt` (GPAW, NequIP and QE are optional and listed there).

## Calibration and caveats

- **Pixel size: 0.157 Å/px (0.0157 nm/px), ~8 nm field of view.** We derived it from the median C–C distance in the frames (9.06 px = 1.42 Å). The Challenge 2.2 lead (A. Raghavan, email of 16 Dec) confirmed it as the consistent calibration for the 512 × 512 `3DStack13-1` files. The 16 nm in the paper refers to the wider dataset, not this stack. Whether these files are a crop of a larger scan is not confirmed. Because the scale comes from C–C, the C–C check is circular, and we do not derive a C–C curve from the frames. The ratio of projected Si–C to C–C (1.593 / 1.422 = 1.12) does not depend on the scale, and DFT gives the same ratio.
- **Identity of the bright atoms.** The organizers' atom list labels them "Si", which is consistent with the source paper, but it cannot be checked from the images alone. In the analysis we call them heavy atoms.
- **Beam-driven motion.** Positions over time reflect beam damage, not thermal equilibrium. We use the frames for geometry (distances), not for energies.

## Team

| Member | Contribution |
|---|---|
| Elena Polyakova | Coordination, quality control of the STEM frames, literature, intermediate reports, video |
| Ameyo Jha | GPAW calculations for the five structures, Manim animations |
| Daniel Aragon Giraldo | Loader and QC, MACE-MP-0 and Quantum ESPRESSO references, vibration scan, literature extraction, repository |
| Juan Pablo Gonzalez Rojas | Ran the GPAW production calculations, NequIP potential |
| Hanan Absike | Validation: model versus experiment, anchor sites, literature notes |

## References

- Kalinin, Dyck, Jesse, Ziatdinov, *Sci. Adv.* 7, eabd5084 (2021): source of the STEM frames.
- Chakraborty et al., *J. Appl. Phys.* 127, 224301 (2020): forces from atomic statistics in STEM.
- Hage et al., *Science* 367, 1124 (2020): vibrational EELS of a single Si in graphene.
- Susi et al. (2014): inversion barrier of the buckled Si (1.08 eV).
- Zhou et al., *Phys. Rev. Lett.* 109, 206803 (2012): SiC₃ sp³-like and buckled, SiC₄ planar.
- Batatia et al.: MACE-MP-0 foundation model.

## License

MIT, see `LICENSE`. The STEM data belong to the organizers and are not redistributed here.

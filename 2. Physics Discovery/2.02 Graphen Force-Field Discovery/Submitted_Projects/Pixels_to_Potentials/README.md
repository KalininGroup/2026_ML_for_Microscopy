# Pixels to Potentials

**Measuring a dopant's force law from a noisy electron-microscope movie.**
**Team HRD:** Dithik Ilapperuma, Jonghun Lee and Alexander Bluff (The University of Manchester, Henry Royce Institute). Supervised by Dr Alex Eggeman.
ML for Microscopy Hackathon 3 (15–17 Dec 2026), challenge **2.2 Graphene Force-Field Discovery**.

## In 30 seconds

- **Problem.** Force laws for dopant atoms in 2D materials are only ever *calculated* (DFT, ML potentials). A STEM movie shows every atom in every frame, so can we *measure* one?
- **Why it's hard.** The textbook route (Boltzmann inversion of bond-length histograms) gives the same "spring" on a twin movie where every atom is frozen: it measures image noise and is **18–80× too soft** (fig21).
- **What we did.** Measured the average Si–C bond four independent ways (incl. our own U-Net atom finder and a differentiable pixel-level image fit), removed each method's bias with a full-movie **digital twin**, and added height and stiffness from MACE-MP-0, checked against experiment.
- **Result.** **U(r) = ½ k (r − r_eq)², r_eq = 1.80 ± 0.03 Å, k = 32 ± 5 eV/Å²**: bond length within 2% of DFT, stiffness model within 3–5% of experiment.
- **Why it matters.** An experimental benchmark for ML potentials, a measured bond for beam-manipulation models, and a recipe that works for any dopant in any 2D material.

![Pipeline](figures/fig18_pipeline_v2.png)

![Why not Boltzmann inversion](figures/fig21_boltzmann_vs_ours.png)

**Links:** [presentation video](https://drive.google.com/file/d/1LYMBVr69crlyw9hZVexWYfSQFlMgKr0I/view?usp=sharing) · [2-page report (Google Doc)](https://docs.google.com/document/d/1_P9UvqAtBHpgIfIMpoBCAEAaMLhz5MdLO4BwGJIGINw) · [supplementary information (S0–S8, figures)](SUPPLEMENTARY.md) · [Valency MCP Bond search log](literature/valency_query_log_background.md) · [step-by-step log](results_log.md) · interactive 3D page: `page/index.html` · videos: [`videos/`](videos/).

## Main result

**Si–C bond:** U(r) = ½ k (r − r_eq)², with r_eq = 1.80 ± 0.03 Å and k = 32 ± 5 eV/Å².

r_eq combines four independent, bias-corrected measurements of the projected bond (provided coordinates, our per-atom fits, our pixel-level fit, our U-Net atom finder: 1.587 ± 0.036 Å) with the Si height from MACE (0.85 Å). The error bar is the spread between methods. (Earlier versions quoted 1.77 ± 0.01 Å from the provided coordinates alone.)

| Quantity | This work | Independent check |
| --- | --- | --- |
| Projected Si–C length (top-down view), twin-bias-corrected | 1.556 ± 0.007 Å (provided coordinates), 1.632 ± 0.024 Å (our per-atom fits), 1.559 ± 0.026 Å (pixel-level fit), 1.598 ± 0.012 Å (U-Net atom finder); consensus 1.587 ± 0.036 Å | MACE-MP-0: 1.591 Å |
| Si–C / C–C length ratio (no calibration needed) | 1.091 ± 0.005 (provided), 1.144 ± 0.017 (our fits) | MACE: 1.115 |
| Same bond with 0, 1 or 2 hole-edge neighbours | 1.557 / 1.562 / 1.541 Å (± 0.01–0.02) | Local property: same within errors |
| First vs second half of the movie | 1.560 vs 1.552 Å | Consistent |
| 3D Si–C length r_eq (with Si height 0.85 Å) | 1.80 ± 0.03 Å | DFT 1.762 Å; Hofer et al. exp. 1.68 ± 0.07 Å |
| C–C stiffness from MACE | 45.0 eV/Å² | Literature (DFT Morse): 43.8 eV/Å² |
| Bulk SiC / diamond bond-stretch stiffness from MACE | 18.4 / 30.8 eV/Å² | Experiment (elastic constants): 17.9 / 29.5 eV/Å² (+3% / +4%) |
| Si–C stiffness from MACE (three methods) | 26–36 eV/Å² (0.59–0.81 × C–C) | Si vibration, calibrated on C: 52 meV vs 55 meV from DFT + vibrational EELS (−5%) |

![Every estimate and check on one page](figures/fig17_evidence.png)

![Si–C bond and force law](figures/fig6_sic_bond.png)

## How we got there

1. **Calibrate and clean** (`src/baseline.py`). Pixel size from the C–C bond (0.157 Å/px),
   Si labels checked against brightness, bonds between three-coordinated atoms only.
2. **Baseline** (`src/baseline.py`). Boltzmann inversion of bond-length histograms. Gives
   k(Si–C)/k(C–C) = 0.14, but the next step shows this cannot be trusted.
3. **Noise budget** (`src/blur.py`, `src/positions.py`, fig3). The image noise sets a floor
   of 0.12 Å on the C–C bond spread; the provided coordinates show only 0.088 Å, so they
   carry a smoothing prior. Bond *fluctuations* are not usable for stiffness on these data.
4. **Average push around Si** (`src/strain.py`, fig4). Averages beat noise: the first ring of
   C around Si is pushed out by 0.16–0.18 Å, measured to ±0.02 Å.
5. **Independent reference** (`src/mace_ref.py`). MACE-MP-0 relaxation of Si in a 448-atom
   sheet: Si sits 0.85 Å above its neighbours in a local bulge; projected Si–C 1.591 Å.
6. **Synthetic recovery test** (`src/synthetic.py`, fig5). Fake movies with a known push,
   rendered with the measured noise, run through the pipeline. It recovered the truth,
   quantified a 21% shrinkage of fits started from an unpushed guess, and caught a
   shell-sorting error (now fixed by sorting on the bond graph).
7. **Where the Si sits.** Most three-coordinated Si have a hole-edge atom as a direct
   neighbour (only ~10% are more than 3 Å from an edge), so the strain beyond the first ring
   is set by holes. The force law is therefore built on the local Si–C bond.
8. **Si–C bond law** (`src/bond.py`, `src/springs.py`, `src/single_bond.py`,
   `src/forcematch.py`, `src/si_phonons.py`). Bond length by environment and movie half;
   stiffness from three MACE estimates; vibration check against DFT and vibrational EELS.

9. **Learned length reader** (`src/learned_bond.py`, `src/learned_bond_checks.py`, fig8, fig9).
   A small CNN trained on 40,000 synthetic patches (known bond length, measured noise and
   blur, holes) reads the projected Si–C length directly from the raw images: 1.607 Å.
   A prior-shift test shows this is not a measurement: moving the training range by ±0.05 Å
   moves the real-data answer by ±0.04 Å (1.569 / 1.607 / 1.654 Å). On real images the network
   mostly returns its prior, a synthetic-to-real gap. Reported as a negative result.
10. **External checks on bulk crystals** (`src/bulk_check.py`). MACE reproduces measured
   bond-stretch stiffness of 3C-SiC and diamond within 3–4%, but its shear constants are too soft.
11. **Unsupervised map and label audit** (`src/si_vae.py`, fig10). A VAE on all Si patches finds
   one main axis (vacuum vs contamination nearby). It cannot see the labelled coordination,
   and checking why showed that about half of the 'hole-edge' Si have something as bright as a
   C atom at their 'empty' third site: the labels miss atoms at edges.
12. **Physics check of the synthetic images** (`src/abtem_check.py`, fig11). A full abTEM
   multislice simulation of the MACE structure predicts the measured Si peak width within 1%
   and shows Gaussian fits read the Si–C bond only ~0.01 Å short, so our fast renderer is good
   enough to train on.
13. **Learning the bond from the pixels** (`src/image_fit.py`, `src/loss_landscape.py`, fig14, fig15).
   One differentiable image model (torch, Poisson likelihood) fitted to all 275 Si patches at once
   by gradient descent. Projected Si–C 1.572 ± 0.026 Å (frame bootstrap); on abTEM test images with
   a known answer it recovers 1.591 Å to +0.006 Å. Video: the optimiser rolling into the valley.
14. **Digital twin** (`src/twin_movie.py`, `src/twin_check.py`, fig16). The whole movie redrawn from our
   law (holes and contamination copied from the real frames) and run through the same pipeline.
   It measures each method's bias in a realistic setting (Gaussian fits −0.023 Å, pixel fit
   +0.012 Å) and shows real Si–C bonds scatter twice as much as image noise alone explains.
15. **Our own atom finder** (`src/atom_finder.py`, `src/atom_finder_eval.py`, fig19). A small U-Net
   trained only on synthetic frames finds 97% of the labelled atoms and labels Si correctly 99% of
   the time on test images. Its own coordinates give the projected Si–C as 1.598 ± 0.012 Å after
   the twin bias (−0.013 Å) is removed: a fourth independent value, close to MACE (1.591 Å). It also
   adds ~300 atoms per frame that the labels lack, mostly along contamination edges; we cannot tell
   real edge atoms from contamination grains there, so they are not used. Retraining with
   amorphous-carbon contamination (v2) barely changed this.
16. **Why not the textbook method?** (`src/boltzmann_compare.py`, fig21). Boltzmann inversion turns a
   bond-length histogram into an energy curve. Run on a digital-twin movie where every atom is frozen
   (only image noise), it gives the same C–C "spring" as the real movie (κ 99 vs 97 Å⁻²), and on the real
   movie its stiffness is 18× (C–C) and 80× (Si–C) softer than the true bonds at 300 K. It measures
   noise, not physics, which is why we built the method above.
17. **Pipeline diagram** (`src/pipeline_figure.py`, fig18 v2) and a **3D page demo recording** (`videos/3d_page_demo.mp4`).
18. **Rotatable 3D page** (`page/index.html`, fig20): the MACE Si site in 3D with a slider that stretches the Si–C bond along the force law, and a top-down "microscope view" that shows why the projection hides the height.
19. **Evidence summary** (`src/evidence.py`, fig17, fig18): every estimate and check on one page.
20. **Videos** (`src/videos.py`, `src/energy_wells.py`, `videos/`): tracked movie, aligned Si average,
   3D bulge, Si vibration, and the force law as two 3D energy wells (fig12: Si sits in a well about
   half as steep as C).

## Limits

- Stiffness comes from MACE, not from the images: these data cannot measure it (step 3).
- The 3D bond length needs the Si height, which the top-down view cannot see (MACE value used).
- Most Si sit at hole edges, so this is the bond law near edges as much as in perfect graphene.
- The provided labels miss some atoms at hole edges (step 11), so edge counts are uncertain; the bond law uses only Si with three labelled C neighbours.
- Our U-Net's extra atoms (mostly at contamination edges) cannot be checked against a known answer, so edge-atom counts stay uncertain.
- The four bias-corrected length measurements spread by ±0.036 Å, more than their individual errors: the projected length is known to about 2%.
- The CNN does not transfer from synthetic to real images (step 9), so it adds no independent length.
- MACE's absolute vibration energies are ~30% low in our small-cluster calculation (for C as well as Si); the Si check is therefore made relative to C.

## Run it

```bash
pip install -r requirements.txt
bash data/fetch_data.sh                 # downloads the two .npy files from the challenge repo
python src/baseline.py data .           # calibration + baseline (seconds)
python src/blur.py data .               # noise budget (~1 min)
python src/mace_ref.py .                # MACE relaxation (~15 min on CPU)
python src/springs.py .                 # MACE stiffness + flat spring model (~3 min)
python src/strain.py data .             # push around Si (~20 s)
python src/synthetic.py .               # synthetic recovery test (~15 s)
python src/single_bond.py .             # second stiffness estimate (~1 min)
python src/forcematch.py .              # force-matching estimate (~4 min)
python src/bond.py data .               # Si-C bond and force law (~20 s)
python src/si_phonons.py .              # Si vibration check (~30 min)
python src/bulk_check.py .              # bulk SiC / diamond elastic constants (~2 min)
python src/learned_bond.py data .       # CNN length reader (~30 min on 4 CPU cores)
python src/learned_bond_checks.py data . # prior shift + 5-seed ensemble (~2 h)
python src/si_vae.py data .             # VAE map + label audit (~3 min)
python src/abtem_check.py .             # abTEM multislice check (~3 min; pip install abtem)
python src/energy_wells.py .            # 3D energy-well figure + video (~1 min)
python src/image_fit.py data .          # pixel-level fit (~3 min)
python src/image_fit.py data . --validate   # same fit on abTEM test images (~3 min)
python src/image_fit.py data . --bootstrap  # frame bootstrap (~8 min)
python src/image_fit_figure.py data .   # fig14
python src/loss_landscape.py data .     # fig15 + loss_landscape.mp4 (~4 min)
python src/twin_movie.py data . twin_data   # digital twin movie + twin_side_by_side.mp4 (~1 min)
# run bond.py and image_fit.py on twin_data with a scratch out dir (needs copies of results/baseline.json,
# blur.json, mace_*.json in <scratch>/results), then copy their bond.json and image_fit.json into results/twin/
python src/twin_check.py data twin_data results/twin .   # fig16
python src/atom_finder.py data .        # U-Net atom finder v1 (~7 min)
python src/atom_finder.py data . --amorphous   # v2 with amorphous contamination (~6 min)
python src/atom_finder_eval.py data twin_data .  # twin bias, real Si-C, fig19 (~4 min)
python src/evidence.py .                # fig17 evidence summary + fig18 pipeline
python src/boltzmann_compare.py data twin_data .   # fig21 Boltzmann inversion vs frozen twin (~4 min)
python src/pipeline_figure.py data .    # fig18_pipeline_v2
python src/videos.py data .             # the four MP4s (needs ffmpeg)
```

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | All analysis scripts (one per step above) |
| `results/` | Machine-readable results (JSON) and the relaxed MACE structure |
| `figures/` | Figures for the summary and video |
| `videos/` | MP4 clips for the video |
| `SUPPLEMENTARY.md` | Supplementary information for the 2-page report (S0–S8, figures) |
| `results_log.md` | Dated log of every step and number |
| `literature.md`, `literature/` | References, BibTeX, and the Valency MCP search log |

## Literature with Valency MCP Bond

All literature work used Valency's MCP server (MCP Bond) from Claude: 22 logged query rounds (semantic search, title search, similar papers, citing papers, BibTeX export, ID look-ups), listed with what each changed in [`literature/valency_query_log_background.md`](literature/valency_query_log_background.md) (summary table: [SUPPLEMENTARY.md, S7](SUPPLEMENTARY.md#s7-literature-with-valency-mcp-bond)). It shaped the project at four points:

- **Gap:** the closest prior work (Chakraborty et al. 2020, arXiv 2002.05689) has 5 citers and none redo it, so a noise-aware, validated Si–C law is open.
- **Reference values:** DFT Si–C 1.762 Å (Nosraty-Alamdary 2017), experiment 1.68 ± 0.07 Å (Hofer 2018), C–C stiffness 43.8 eV/Å² (Kalosakas 2013).
- **Checks:** Si vibration 55 meV from DFT + vibrational EELS (Bao 2023) and the known softening of universal ML potentials (Deng 2024).
- **Final report:** every reference was re-checked through Valency on 17 Dec.

## Data and literature

Data: Kalinin, Dyck, Jesse, Ziatdinov, *Science Advances* 7, eabd5084 (2021),
[arXiv:2006.10267](https://arxiv.org/abs/2006.10267), mirrored in the
[challenge repository](https://github.com/KalininGroup/2026_ML_for_Microscopy). Not committed
here (52 MB); `data/fetch_data.sh` downloads it. Literature was searched with the Valency MCP;
every query and what it changed is in `literature/valency_query_log_background.md`.

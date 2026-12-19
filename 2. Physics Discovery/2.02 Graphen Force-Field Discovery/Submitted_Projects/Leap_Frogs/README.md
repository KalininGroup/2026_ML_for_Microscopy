# Leap Frogs: Beam-Driven Si Jumps Reveal the Si–C Force Field in Graphene

[![Beam-driven MD of Si in graphene next to the same region of the real STEM movie](video/beam_md/beam_md_film_edge_s3.gif)](video/beam_md/beam_md_film_edge_s3.mp4)

*The measured movie (left) and a simulated one of the same region (middle: as a STEM image, right: ball-and-stick
model), first 25 frames. The simulation starts from the Si atoms and holes of the movie's first frame and is then
molecular dynamics with our fine-tuned MACE model, driven by electron impacts drawn from the 100 kV beam on the C atoms
next to Si and at the hole edges; no rate in it is fitted to the movie. The holes grow at a similar rate (4.6 atoms lost
per frame in the simulation, 3.6 in the movie) and Si at hole edges jump nearly as often (0.16 vs 0.19 per frame). Si embedded
in intact lattice jump about half as often as in the movie, and the movie's Si disappear far more often
([`ff22/RESULTS.md`](ff22/RESULTS.md), last three sections). Click for the full-resolution video
([`beam_md_viz.py`](ff22/beam_md_viz.py)).*

Entry for the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/)
(Dec 15–17, 2026), challenge **2.2 Graphene Force-Field Discovery**.

From a 50-frame HAADF-STEM movie of Si-doped graphene (100 kV, 33.5 s per frame; Valleti, Ziatdinov and Kalinin,
Sci. Adv. 7, eabd5084, 2021) we measure two things, **how long the Si–C bond is** and **how much energy it takes to
break it**, and then test which atomistic model (MACE, GFN2-xTB, DFT) gets both right on data the fits never saw.

| Deliverable | File |
|---|---|
| Summary (2 pages + references) | [`paper/summary.pdf`](paper/summary.pdf) |
| Supplementary figures | [`paper/supplement.pdf`](paper/supplement.pdf) |
| 2-minute video | uploaded separately with the submission; built by [`video/make_video.py`](video/make_video.py), text in [`video/narration.md`](video/narration.md) |
| All numbers, with the script behind each | [`ff22/RESULTS.md`](ff22/RESULTS.md) |
| Shorter report | [`ff22/WRITEUP.md`](ff22/WRITEUP.md) |
| Interactive notebook (marimo) | [`notebooks/forcefield.py`](notebooks/forcefield.py), static export [`notebooks/forcefield.html`](notebooks/forcefield.html) |

Code, analyses and texts were produced with AI assistance (Claude, Anthropic) under the team's direction.

## Main results

| Quantity | Result | Checked against |
|---|---|---|
| Si–C length of 3-fold Si, seen from above | **1.62 ± 0.05 Å** (image fit of 38 averaged sites) | simulated images with known answer; MACE-MP-0 1.58 Å; fine-tuned MACE 1.61 Å |
| Si–C bond-length parameter of the force field | **1.91 Å** (1.77–2.09) | 4-fold and edge Si structures not used in the fit (bond lengths within 2 %) |
| Jump or loss of a 3-fold Si per frame | **0.19** (0.16–0.22), n = 239 | first half of the movie predicts 10 of 12 event counts in the second half |
| Displacement threshold of a C next to Si | **16.4–17.1 eV** (pristine C: about 21 eV) | DFT (PBE), GFN2-xTB and a DFT-trained MACE model lie inside the movie's band |
| Jump rate from a DFT-trained MACE model, nothing fitted to the movie | **0.18 per frame** (observed 0.19) | DFT kicks in directions held out of the training |
| Ratio of jump rates at 60 and 55 kV, same model | **9.8** | 9.9 ± 1.5 (Tripathi et al., Nano Lett. 18, 5319, 2018) |
| Forecast | about 5× fewer jumps per electron at 80 kV than at 100 kV | not yet measured |

![The fitted force field](ff22/final_laws.png)
*Bond-stretch energy and force for C–C and Si–C, and the image fit that fixes the Si–C length.*

![Kick thresholds from four models against experiment](ff22/ladder_nice_video.png)

<img src="ff22/kv_forecast.png" width="520" alt="Predicted Si jump cross-section against beam voltage">

### How the method works, in short
- **Images, not atom positions.** Each frame averages over 33.5 s, so the spread of bond lengths is localisation noise
  (0.08 Å), not thermal motion, and the beam keeps the sample out of equilibrium. Boltzmann inversion of bond-length
  histograms is therefore invalid. The atom finder is also biased next to the bright Si. We fit simulated HAADF images
  of relaxed structures to averaged image patches instead.
- **Force field.** A Keating-type valence force field in torch (Morse stretch, angle bend, out-of-plane term). C–C
  terms are force-matched to MACE-MP-0, the Si–C length comes from the image fit.
- **Bond breaking.** Si atoms are tracked through the movie. Jump rate ÷ electron dose gives a cross-section, and
  McKinley–Feshbach knock-on theory with thermal vibration turns it into a displacement threshold.
- **Model test.** Kick molecular dynamics (one C gets the energy an electron would transfer) with MACE-MP-0, GFN2-xTB,
  DFT (CP2K) and a MACE model fine-tuned on DFT kicks. The threshold varies with lattice vibration by about 1 eV;
  including this spread is what gives the measured energy dependence at 55–60 kV.

### What does not work, and what we do not claim
- The absolute jump rate at 60 kV (Susi et al., PRL 113, 115501, 2014) is 7× above the model. A localised electronic
  excitation could supply the missing ≈ 1 eV (TDDFT on a flake: 1.1–1.4 eV), but we have no dynamical model of it.
- Simulated jumps move the Si by one bond (1.4–1.5 Å), as observed (1.35 Å), but the observed jump directions do not
  follow the bond directions. The jump mechanism is an assumption from DFT-MD, not a result of the movie.
- The fine-tuned model is still about 1 eV too soft in two kick directions. If that held for all directions, its
  100 kV rate would drop to 0.12 per frame.
- A top view cannot measure how far the Si sticks out of the sheet. The beam current is nominal (20 pA); ±30 % moves
  the threshold by about 1 eV. Edge and 4-fold Si dynamics are not modelled.

## Running the code

### 1. Install
Python 3.10–3.12. A CPU is enough for everything except the cluster jobs listed below.

```bash
git clone https://github.com/FreeedericSchubert/leap-frogs-beam-driven-si-jumps-reveal-the-si-c-force-field-in-graphene.git
cd leap-frogs-beam-driven-si-jumps-reveal-the-si-c-force-field-in-graphene
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the data
Downloads the two public challenge files (55 MB) into `data/`:

```bash
python data/get_data.py
```

The scripts look for the data in `data/`, or in the folder named by the environment variable `MH3_DATA`.

### 3. Run
**All scripts are run from inside `ff22/`** (they read `models/...` and result files relative to that folder).
Every script starts with a docstring that says what it does and which file it writes. Intermediate results are
committed, so each stage can be run on its own.

```bash
cd ff22
```

| Stage | Commands, in order | Writes | Time (laptop CPU) |
|---|---|---|---|
| Tracking and jump statistics | `python track.py`, `python si_refine.py`, `python dynamics.py`, `python dynamics_heldout.py`, `python jump_vectors.py` | `track.npz`, `si_disp.pkl`, `dynamics.json`, `dynamics_heldout.json`, `jump_vectors.json` | minutes |
| Reference structures and force field | `python relax_models.py`, `python mace_set.py`, `python fit_mace.py` | `models/`, `params_mace.json` | tens of minutes |
| Image fit of the Si–C length | `python patches.py`, `python fit_exp.py`, `python fit_si_r0.py`, `python plot_final.py` | `exp_patches.npz` (330 MB, not in git), `fit_exp.json`, `fit_si_r0.json`, `final_laws.png` | tens of minutes |
| Kick thresholds (MACE-MP-0) | `python md_threshold.py pristine 1`, `python md_threshold.py si_nb 1`, `python md_threshold.py si_nb -1` | `md_thr_*.json` | about 2 min per run |
| Fine-tuned model: geometry | `python relax_v2.py` | `relax_v2.json` | 15 min |
| No-fit rate predictions | `python kv_nofit.py`, `python kv_forecast.py` | `kv_nofit.json`, `kv_forecast.json`, `kv_forecast.png` | 15 min; the forecast reuses `kv_forecast_tab.json` (delete it to recompute, about 1 h) |
| Figures | `python ladder_nice.py video`, `python tddft_plot.py` | `ladder_nice_video.png`, `tddft_scan.png` | seconds |

Useful options of `md_threshold.py` (environment variables): `DEVICE=cuda`, `THETA`/`PHI` for tilted kicks,
`QUENCH=1` to relax the end state, `TRAJ=1` to write a trajectory, and for the fine-tuned model
`CALC=mace_ft MACE_MODEL=handoff_models/mh3_ft_v2.model FTTAG=ft2_`. Example:

```bash
OMP_NUM_THREADS=4 CALC=mace_ft MACE_MODEL=handoff_models/mh3_ft_v2.model FTTAG=ft2_ python md_threshold.py si_nb 1 13 17
```

Checked from a fresh clone with the committed intermediates: `jump_vectors.py`, `dynamics_heldout.py`,
`ladder_nice.py`, `tddft_plot.py`, `kv_forecast.py` and `si_refine.py` run and reproduce the committed outputs. The
other stages were run during the hackathon but not re-run from a clean clone, and the times are rough.

### 4. Cluster results (not reproducible on a laptop)
DFT (CP2K: PBE and PBE0 kicks, excitation scans, TDDFT), the fine-tuning of MACE and the full angle-resolved kick maps
ran on a SLURM cluster. The job scripts are in [`ff22/curta/`](ff22/curta), the inputs are written by the `dft_*.py`
and `ft_*.py` scripts, and the outputs are committed in [`ff22/curta_out/`](ff22/curta_out) and
[`ff22/dft_out/`](ff22/dft_out), so everything downstream runs without a cluster. The fine-tuned models are in
[`ff22/handoff_models/`](ff22/handoff_models) (`mh3_ft_v2.model` is the one used for the predictions).

### 5. Summary, video, notebook
```bash
cd paper && pdflatex summary.tex && pdflatex summary.tex
```
```bash
python video/make_video.py
```
```bash
marimo run notebooks/forcefield.py
```
The video needs `ffmpeg`. The Colab notebooks in [`colab/`](colab) were written for the team while the repository was
private (their first cell clones with a token) and may need adapting.

## Layout
| Path | What |
|---|---|
| `data/get_data.py` | downloads the public challenge data |
| `ff22/common.py` | data loading, calibration (0.1587 Å/px from the graphene FFT spot) |
| `ff22/vff.py`, `imgmodel.py`, `fit_exp.py`, `fit_si_r0.py` | valence force field, HAADF image model, image-space fit |
| `ff22/track.py`, `si_refine.py`, `dynamics.py`, `mf.py` | tracking, jump probabilities, McKinley–Feshbach cross-sections |
| `ff22/md_threshold.py`, `ed_angle.py`, `kv_*.py` | kick MD thresholds, angle-resolved cross-sections, predictions at other voltages |
| `ff22/ft_*.py`, `dft_*.py`, `curta/` | fine-tuning and DFT inputs, cluster job scripts |
| `ff22/models/`, `handoff_models/` | relaxed structures, fine-tuned MACE models |
| `paper/`, `video/`, `notebooks/` | summary, video builder, interactive notebook |
| `sim/`, `colab/team_starter.ipynb` | earlier simulation starter, not used for 2.2 |

## Data and references
- Data: challenge repository [KalininGroup/2026_ML_for_Microscopy](https://github.com/KalininGroup/2026_ML_for_Microscopy),
  from M. Valleti, M. Ziatdinov, S. V. Kalinin, Sci. Adv. 7, eabd5084 (2021).
- External measurements used for tests: T. Susi et al., PRL 113, 115501 (2014) and Nat. Commun. 7, 13040 (2016);
  M. Tripathi et al., Nano Lett. 18, 5319 (2018).
- Tools: MACE-MP-0 (Batatia et al., arXiv:2401.00096), abTEM (Madsen and Susi, Open Res. Eur. 1, 24, 2021), CP2K,
  GFN2-xTB (tblite), ASE.

<p align="center">
  <img src="assets/banner.png" alt="TwistLock: fit the microscope, then read the cascade. A real STM cascade from Wong et al. 2020, which TwistLock places at a twist angle of 1.06 ± 0.02°, beside the project title." width="100%">
</p>

<p align="center">
  <a href="https://kaliningroup.github.io/mic_hackathon_3/"><img src="https://img.shields.io/badge/MIC_Hackathon_3-challenge_2.3-DE4968?style=flat-square&labelColor=1F1640" alt="MIC Hackathon 3, challenge 2.3"></a>
  <a href="#-results"><img src="https://img.shields.io/badge/dev-60%2F60_exact-DE4968?style=flat-square&labelColor=1F1640" alt="dev: 60/60 exact"></a>
  <a href="#-results"><img src="https://img.shields.io/badge/synthetic-600%2F600_exact-DE4968?style=flat-square&labelColor=1F1640" alt="synthetic: 600/600 exact"></a>
  <a href="#-results"><img src="https://img.shields.io/badge/score-0.833_%E2%86%92_1.000-DE4968?style=flat-square&labelColor=1F1640" alt="score: baseline 0.833, TwistLock 1.000"></a>
  <a href="#-real-magic-angle-samples-fitted-blind"><img src="https://img.shields.io/badge/real_maps-5_fitted_blind_%C2%B7_3_devices-8C2981?style=flat-square&labelColor=1F1640" alt="5 real maps from 3 devices fitted blind"></a>
  <a href="#-run-it"><img src="https://img.shields.io/badge/python-3.10%2B-8C2981?style=flat-square&labelColor=1F1640" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-8C2981?style=flat-square&labelColor=1F1640" alt="MIT licence"></a>
</p>

<p align="center">
  <b>Magic-angle graphene shows its physics as a cascade in STM maps. The microscope bends the axes.<br>
  TwistLock fits the microscope first, then reads the twist angle, the screening and w0/w1.</b>
</p>

<p align="center">
  <a href="docs/TwistLock_2min.mp4"><img src="https://img.shields.io/badge/%E2%96%B6_watch_the_2--min_video-DE4968?style=for-the-badge" height="36" alt="Watch the 2-minute video"></a>
  &nbsp;
  <a href="Cascade_Hunters_summary.pdf"><img src="https://img.shields.io/badge/read_the_2--page_summary-8C2981?style=for-the-badge" height="36" alt="Read the 2-page summary"></a>
  &nbsp;
  <a href="#-run-it"><img src="https://img.shields.io/badge/run_it-1F1640?style=for-the-badge" height="36" alt="Run it"></a>
</p>

<p align="center">
  <img src="docs/highlights.gif" alt="The project in nine slides: the problem, why the baseline slips, the distortion fit, the scores, the real samples and the solver check" width="820">
  <br>
  <sub><i>The whole project in about 20 seconds. Full version with narration: <a href="docs/TwistLock_2min.mp4">docs/TwistLock_2min.mp4</a></i></sub>
</p>

## 💡 The idea

Twist two graphene sheets by about 1.1° and the electrons start to behave together: as you fill the flat bands, the
spectral peak jumps back to the Fermi level at every integer filling. That **cascade** encodes the twist angle θ,
the screening ε and the corrugation ratio w0/w1.

The baseline already sees through noise and broadening. It slips when the microscope **moves features along the
axes**: a gate-to-filling map that is off, and a bias offset that grows with filling (tip gating). So TwistLock
fits those distortions explicitly, for every candidate cascade, inside the prior range of each difficulty level,
and only then compares spectra. Fit the microscope, then read the cascade.

<p align="center">
  <img src="results/figures/fig1_distortion_fit.png" alt="Left: a hard pseudo-experiment. Middle: the true cascade on the nominal axis, resets misaligned. Right: the same cascade with the fitted gate map and tip gating, correlation 0.995" width="100%">
  <br>
  <sub><i>A hard item. The baseline picks θ 1.04°. With the fitted gate map and tip gating the true cascade (θ 1.02°, ε 7) lines up at correlation 0.995.</i></sub>
</p>

## 🏆 Results

### Task 2: identify the cascade

| Set | Method | easy | medium | hard | overall (weighted near-hit) |
|---|---|---|---|---|---|
| official dev (60 items) | baseline | 0.95 | 0.75 | 0.85 | 0.833 |
| official dev (60 items) | **TwistLock** | **1.00** | **1.00** | **1.00** | **1.000** · exact hits 60/60 |
| 600 fresh synthetic items, official generator | baseline | 0.98 | 0.93 | 0.74 | 0.847 |
| 600 fresh synthetic items, official generator | **TwistLock** | **1.00** | **1.00** | **1.00** | **1.000** · exact hits 600/600 |

The synthetic set reproduces the baseline's published test score (0.842), so it is a fair stand-in for the hidden
test set. TwistLock also recovers the microscope itself: on hard items the fitted distortions land within
0.07 V (charge-neutrality offset), 0.03 V/ν (lever arm), 0.07 meV (bias offset) and 0.05 meV/ν (tip gating) of the truth.

<p align="center">
  <img src="results/figures/fig2_scores.png" alt="Near-hit rate by level, baseline against TwistLock" width="47%">
  <img src="results/figures/fig3_fitted_vs_true.png" alt="Fitted against true distortions" width="100%">
</p>

📤 Test predictions (240 items, with sigmas): [`results/task2/submission_test.csv`](results/task2/submission_test.csv).
Per item, the best cascade, its correlation, the margin to the runner-up and the fitted distortions:
[`results/task2/submission_test_details.csv`](results/task2/submission_test_details.csv).

## 🔬 Real magic-angle samples, fitted blind

Same matcher, pointed at real STM maps. The authors' calibration is only the centre of a wide search and their
twist angle is read only after the fit, for the comparison.

| Map | Device | Site | Reported θ | **TwistLock θ (blind)** | Difference |
|---|---|---|---|---|---|
| Wong et al., Nature 2020, Fig. 1c | A | AA | 1.06° | **1.061 ± 0.022°** | 0.001° |
| Wong et al., Nature 2020, Fig. 1c, high-res file (second scan, holes only) | A | AA | 1.06° | **1.029 ± 0.011°** | 0.031° |
| Oh et al., Nature 2021, Fig. 1c | A | AA | 1.13° | **1.087 ± 0.016°** | 0.043° |
| Wong et al., Nature 2020, Fig. 3a (0.2 % heterostrain) | B | AB | 1.05° | **1.061 ± 0.026°** | 0.011° |
| Choi et al., Nature Physics 2021, Fig. 4a | Choi | AB | 1.06° | **1.037 ± 0.016°** | 0.023° |

**All five maps, from three devices and both stacking sites, land within 0.05° of the published twist angle, from
the spectra alone** (mean difference 0.022°). Wong 2020 and Oh 2021 come from the same device, and TwistLock reads
them consistently: 1.061 ± 0.022° and 1.087 ± 0.016° (difference 0.026 ± 0.027°). A second scan of that device
(the high-resolution file, hole side only) reads 1.029 ± 0.011°, matching the hole half of the first scan, whose
best point is θ 1.04°. A second Princeton device (device B, an AB site with 0.2 % heterostrain) comes out at
1.061 ± 0.026° against a reported 1.05°. For Wong 2020 and Oh 2021, holding the gate map at the authors'
calibration gives the same best points, so the agreement does not come from the extra freedom.

<sub><i>The device B map and the repeat scan were added after the video and the 2-page summary were made, with the
same pipeline and search ranges (<a href="scripts/fit_more_panels.py">scripts/fit_more_panels.py</a>,
<a href="results/task3/real_fits_more.csv">results/task3/real_fits_more.csv</a>).</i></sub>

<p align="center">
  <img src="results/figures/fig5_real_vs_fit.png" alt="Real STM maps (left) beside the best-matching theory cascade (right) for Wong 2020, Oh 2021 and Choi 2021" width="80%">
  <br>
  <sub><i>Left: the measured maps, background removed, on the fitted filling axis. Right: the best theory cascade. Bars: pinned windows.</i></sub>
</p>

## 🧩 Task 1: experiment and theory, feature by feature

[`scripts/task1_compare.py`](scripts/task1_compare.py) follows the spectral peak column by column on each fitted map
and on its best theory cascade (same axes, same fitted distortions), then measures the features the brief names: the
share of each filling interval where the peak stays pinned at the Fermi level (within 4 meV), the width of the pinned
windows (each one ends at a reset), and the branch energy just after a reset. Per-interval values are in
[`results/task1/`](results/task1/).

| Map | Pinned share, holes<br>data / theory | Pinned share, electrons<br>data / theory | Median window width (ν)<br>data / theory | Median branch energy (meV)<br>data / theory |
|---|---|---|---|---|
| Wong 2020, Fig. 1c (device A, AA) | 0.28 / 0.25 | 0.00 / 0.06 | 0.39 / 0.17 | 5.8 / 12.0 |
| Oh 2021, Fig. 1c (device A, AA) | 0.25 / 0.25 | 0.26 / 0.13 | 0.31 / 0.39 | 14.2 / 8.8 |
| Wong 2020, Fig. 3a (device B, AB) | 0.04 / 0.17 | 0.00 / 0.05 | 0.11 / 0.23 | 15.4 / 6.4 |
| Choi 2021, Fig. 4a (AB) | 0.00 / 0.37 | 0.35 / 0.11 | 0.04 / 0.26 | 12.5 / 11.0 |
| CT-QMC reference / IPT at the same point (θ 1.05°, ε 6) | 0.71 / 0.43 | 0.69 / 0.45 | 0.63 / 0.32 | 10.8 / 7.0 |

**Where theory works**
- **The hole side at AA sites.** Both AA maps stay pinned over the same share of the hole side as their best theory
  cascade: 0.28 against 0.25, and 0.25 against 0.25.
- **Branch energies are on the right scale:** 6–15 meV in the data, 6–12 meV in theory. They scatter both ways, so
  they constrain ε only loosely.

**Where it fails**
- **AB sites.** Both AB maps pin far less than their theory cascade (hole side 0.04 and 0.00, against 0.17 and 0.37).
  The flat-band states are concentrated on AA sites, so a weaker cascade at AB sites is expected. θ still lands within
  0.03° at both.
- **The electron side.** Data and theory disagree in both directions there (Oh 2021: 0.26 against 0.13; Wong 2020
  device A: 0.00 against 0.06), and the two halves of a map prefer different parameters (see the honest notes). This
  points to physics the grid leaves out, such as particle–hole asymmetry and heterostrain.
- **The solver itself.** Against the exact CT-QMC reference at the same point, IPT pins over 0.43–0.45 of the range
  instead of about 0.70, with windows half as wide (0.32 against 0.63 in ν). That is the narrowing the organisers
  warned about, measured, and it is why ε read off an IPT fit leans toward weak interaction (next section).

## ⚛️ Checking the theory against the exact solver

The challenge's theory grid uses a fast solver (IPT). We measured how far it sits from the accurate one (CT-QMC,
θ = 1.05°, ε = 6) on identical axes, feature by feature:

- IPT pins the peak at the Fermi level over **about half** the filling range: windows 0.21–0.32 wide in ν, against 0.53–0.74 for CT-QMC.
- IPT windows start about 0.2 later and **reset about 0.1 earlier** in filling.
- On the hole side, IPT branches sit much higher after a reset (up to about 39 meV, against 14–17 meV).

And the part that matters for reading real data: **matched against the IPT grid, the CT-QMC cascade comes out at
θ = 1.04°, within 0.01° of its true 1.05°**, at every broadening. θ is the robust read-out. ε and w0/w1 trade off
against each other and against the broadening, and IPT pulls them toward weak interaction, which is exactly what
the real-sample fits show.

<p align="center">
  <img src="results/figures/fig4_ipt_vs_qmc.png" alt="CT-QMC reference against the IPT grid point on the same axes, and the pinned-window widths per filling interval" width="100%">
</p>

## ⚙️ How it works

1. **Same metric as the baseline.** Clip dI/dV at 0, smooth 1.5 meV along bias, keep |V| ≤ 60 mV, normalise every gate
   column to unit mean, and score a candidate by the Pearson correlation of the whole map.
2. **Fit the microscope for every candidate.** For each of the 86 grid cascades, search exhaustively over the gate map
   `V_g = V_cnp + ν·dV + c_nl·ν²` (offset, lever arm, non-linearity) and the bias shift `dE0 + γν` (offset and tip
   gating). The search follows the generator's prior: either every axis distortion is off, or all are on, each with
   a random sign and 0.7–1.3 × the level's nominal size. For a hard item that is 1 + 1000 × 100 hypotheses (gate maps × bias
   shifts) per cascade. Each gate column is matched to the nearest theory filling, exactly as the generator does.
3. **Make it fast.** For a fixed cascade the correlation splits into per-column dot products with each theory row at
   each bias shift. A small C kernel ([`cascade_hunt/fastmatch.c`](cascade_hunt/fastmatch.c)) computes them once;
   every hypothesis is then a sum of table lookups. About 1 s per item for 86 cascades × 100,000 hypotheses on a laptop CPU.
4. **Posterior and sigmas.** `p(cascade) ∝ exp(β · corr)` with β = 1000 per unit of correlation. The sigmas are the
   posterior spreads of θ, ε and w0/w1, floored at a quarter of the grid step.
5. **Real data.** Real maps carry a static background (tip, setpoint, transmission) that no theory has, so data and
   theory are both high-passed along bias (10 meV). Theory broadening is scanned (1.5, 3, 5 meV), the gate map and bias
   shift get a wide search, and a block bootstrap over the gate axis (30 resamples) gives the uncertainties.

<details>
<summary><b>🧪 Validation details</b></summary>

- **Synthetic sets.** [`scripts/make_synthetic.py`](scripts/make_synthetic.py) draws pseudo-experiments with
  `cascade_hunters.forward`, using the official level/profile/jitter scheme and new seeds.
- **The two closest test items.** Only pe_3766 and pe_4008 have a runner-up with a different w0/w1 within 0.01 in
  correlation. [`cascade_hunt/local_check.py`](cascade_hunt/local_check.py) regenerates replicas from each candidate
  with its fitted distortions: both items are consistent with θ 1.10°, ε 10, w0/w1 0.8 (within 1.6 sd) and not with
  the alternative (8–16 sd away). See [`results/validation/`](results/validation/).
- **A shortcut left out on purpose.** The gate extent of an item carries a hint about its cascade's filling range.
  Used as a hard rule (`--range-rule`, off by default) it is 5× faster and also 600/600 on synthetic data, but on the
  test set it changes one answer (pe_4008) and the local check shows that change is wrong. The submission uses the
  physics-only matcher.

</details>

<details>
<summary><b>🧾 Honest notes</b></summary>

- Real maps correlate with the best theory cascade at 0.17–0.37, against 0.87–0.999 for pseudo-experiments. The
  strongest structure in every real map, the asymmetric band sweep around charge neutrality, is something the
  particle–hole symmetric theory grid cannot produce.
- The hole and electron halves of the same map prefer different (ε, w0/w1), and every real fit needs bias offsets of
  1.5–5 meV and tip gating of 1.75–3 meV/ν (four of the five fits sit at the ±3 meV/ν edge of the tip-gating search).
  Both point to physics the grid leaves out (particle–hole asymmetry, heterostrain, low-temperature order), so the
  real-data ε and w0/w1 should be read as solver-biased; θ is the robust number.
- Not done: new CT-QMC solver runs off the grid (about 20 min per cascade on 12 cores; this ran on 2).

</details>

## 🚀 Run it

Needs Python ≥ 3.10, `gcc` and about 300 MB for the dataset (downloaded from Hugging Face on first use).

```bash
pip install -r requirements.txt
python -m cascade_hunt.predict test results/task2/submission_test.csv   # ~5 min, the scored file
python -m cascade_hunt.predict dev  results/task2/submission_dev.csv
python -m cascade_hunters.score results/task2/submission_dev.csv        # 1.000

# fresh synthetic validation (600 items)
python scripts/make_synthetic.py 200 101 val101.pkl
python scripts/eval_synthetic.py val101.pkl 1 loose                     # TwistLock
python scripts/eval_baseline_synthetic.py val101.pkl                    # baseline

# real samples and the CT-QMC check (~15 min), then the figures and the banner
python -m cascade_hunt.real
python scripts/make_figs_task3.py
python scripts/make_banner.py

# two more real maps (device B and a repeat scan of device A, ~5 min), then the task 1 feature table
python scripts/fit_more_panels.py
python scripts/task1_compare.py
```

The C kernels compile on first import. To use a local copy of the data, set `CASCADE_HUNTERS_DATA=/path`.

## 📁 What's inside

```
cascade_hunt/        matcher (Python + C kernels), predictor, local check, real-data fits
scripts/             synthetic data, evaluation, extra real maps, task 1 comparison, figures, banner
results/task1/       task 1: pinned windows, resets and branch energies, data against theory (CSV, JSON)
results/task2/       test and dev predictions, with per-item details
results/task3/       real-sample fits: landscapes, bootstrap, halves, features (JSON, CSV, maps)
results/validation/  dev score, synthetic scores, local checks
results/figures/     every figure in this README
docs/                the 2-minute video and the highlight reel
Cascade_Hunters_summary.pdf   the 2-page write-up
```

## 🙏 Credits and data

- Built by **Hanah Rahman** for the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) (15–17 December 2026).
- Challenge, starter kit, forward model and theory grid: [omniscale-ai/cascade-hunters](https://github.com/omniscale-ai/cascade-hunters)
  and [tbg-ipt](https://github.com/omniscale-ai/tbg-ipt) (MIT), by Andrey Ustyuzhanin, Tim Wehling, Lorenzo Crippa and Alexander Lichtenstein
  (Constructor Labs and University of Hamburg).
- THF model and DMFT: G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024). THF parameters: D. Călugăru et al., arXiv:2303.03429.
- Experimental data keep the licences of their sources (CC BY 4.0 for Wong et al. 2020, Oh et al. 2021 and Choi et al. 2021).
  The banner shows the Wong et al. 2020 map as fitted here (background removed).
- Code: MIT, see [LICENSE](LICENSE).

# Can we trust the atoms? Ask the shot noise.

Our entry for Microscopy Hackathon 3, challenge 1.18.

## ▶ [Try the interactive explorer](https://raw.githack.com/ishraque2008/can-we-trust-the-atoms/main/docs/index.html)

[![Demo of the interactive explorer: raise the noise, reveal the truth, switch to the trust layer, then add frames](docs/explorer_demo.gif)](https://raw.githack.com/ishraque2008/can-we-trust-the-atoms/main/docs/index.html)

**It runs in your browser, with nothing to install.** (On the first page, click "Open the page".) In one minute you can:

1. **Turn up the noise** and watch the starter report 99 atoms with 93% confidence.
2. **Reveal the truth:** 46 of them are false.
3. **Switch to the trust layer:** 53 atoms stay, 2 are false, and each has an error circle.
4. **Add frames** and see when the microscope can stop, and why a single image stops too early.

There are six held-out test images at twelve noise levels to explore. It also works offline: download
[`docs/index.html`](docs/index.html) and open it.

**More:** [2-page report](docs/summary_1.18_trust_layer.pdf) ·
[2.5-minute video](https://youtu.be/7n934D828Mw) ·
[every number](RESULTS.md)

## The idea

![Same image, two answers](figures/fig0_hero.png)

The image above is from the held-out test set. The starter finder reports 99 atoms and gives the image a
confidence of 0.93. Almost half of those atoms are noise. We did not try to build a better finder. A STEM
image is a count of electrons, so its noise is known physics, and the physics is enough to tell which atoms
the data actually supports, how precisely each one is placed, whether the image should be used at all, and,
on a microscope, when to stop collecting frames.

The trust layer wraps the unchanged starter (or any finder or denoiser) and only ever looks at the image.
Labels are used to score it, never to run it.

## Try it on your own image

```bash
python assess.py my_image.npy --out atoms.csv      # .npy, .tif or .png
```

```
99 peaks found, 53 supported at 5 sigma (image confidence 0.54; the starter alone would say 0.93).
95% error radius: median 1.13 px, worst 4.72 px.
Verdict: do not trust this image as is; collect more dose or frames
```

The docstring of `assess.py` lists what it assumes. The short version: counts or something proportional to
counts, roughly Gaussian columns, and noise that is close to white. If your scan noise is correlated, the
single-image error bars come out too small, and you need repeat frames (see below).

## How it works

![Pipeline](figures/fig_pipeline.png)

| Step | What it does | Code |
|---|---|---|
| Read the noise | Fits var = a·mean + b on each image. Gives back the dose of the synthetic ladder within 3%. | `noise_confidence.py` |
| Test every atom | Matched filter on the raw counts. An atom stays only at z > 5. Image confidence = fraction that stays. | `noise_confidence.py` |
| Certify the image | One threshold, set on 96 validation scenes (fixed-sequence testing, Clopper-Pearson, counted per scene), bounds the failure rate of accepted images. | `accept_rule.py` |
| Fit and bound | Joint Gaussian fit of all columns. Each error circle = Cramér-Rao bound + systematic floor, calibrated once to hold 95%. | `mle.py`, `crlb.py`, `errorbars.py` |
| Correlated noise | Noise covariance from repeat frames (sandwich estimator), and an agent that keeps imaging until the error bars meet the target. | `twin_study.py`, `twin_agent.py` |
| Denoiser audit | Gaussian, NLM, TV and BM3D through the same finder, checked against the raw data and the bound. | `denoise_audit.py` |

## Results

Held-out test: 404 scenes × 12 dose levels = 4,848 images, scored with the challenge's own evaluator.
Settings were frozen on validation first (`FROZEN.md`).

| | Starter | Trust layer |
|---|---|---|
| Failures among the 25% most confident raw images | 19.1% | **0.5%** |
| Images accepted at a certified ≤ 5% failure rate, Gaussian / raw | none certifiable | **95% / 65%** (observed 1.6%) |
| F1, raw finder | 0.829 | **0.923** |
| Mean position error, raw (px) | 0.738 | **0.349**, about 1.3× the Cramér-Rao bound |
| 95% error circles that contain the truth, synthetic / real | n/a | **94.2% / 96%** |
| Digital twin with correlated noise: 95% ellipses that contain the truth, single-image / repeat-frame | | **21% / 94%** |
| Twin agent, runs that meet a 4 pm target, single-image / repeat-frame | | **0 of 8 / 8 of 8**, at half the dose of a safe fixed plan |

![Digital twin](figures/fig3_twin.png)

Things we learned along the way, which are in `RESULTS.md` with the numbers:

- On the real images, 96% of the "false positives" sit within 4 px of the frame edge. They are cut-off
  columns the annotators skipped. With a 2 px border ignored, raw precision goes from 0.924 to 0.996.
- No denoiser beats the Cramér-Rao bound. BM3D gets closest (1.5×). Non-local means erases columns at low
  dose; total variation keeps them but moves them.
- Two single-frame estimators of correlated noise failed our synthetic check (they beat the bound), so we
  dropped them. That is why the correlated-noise part uses repeat frames.
- TEM-view's headless `acquire()` returns the same noise-free image at every dose. The twin study adds its
  own noise with known statistics. Reproducer: `docs/temview_noise_finding.md`.

## Repository

| Path | What |
|---|---|
| `assess.py` | run the trust layer on one image |
| `*.py` | method and experiments (table above) |
| `explorer/` | builds the interactive page `docs/index.html` |
| `FROZEN.md`, `RESULTS.md` | settings frozen before testing; every number, including what failed |
| `figures/` | all figures and their scripts (`make_*.py`); `*_dark.png` are the dark versions |
| `docs/` | 2-page summary (.md, .docx, .pdf), TEM-view note |
| `sim/` | noise-free TEM-view SrTiO₃ frames used as the twin's ground truth |

## Reproduce

The starter `DL4EM/michack3-trustworthy-atoms` and `Advanced-EM/TEM-view` (commit `54f8bba`) sit next to
this folder in `../repos/`. The starter's environment also needs `pandas scikit-image bm3d imageio-ffmpeg`
(`requirements.txt`).

```bash
PY=../repos/DL4EM_michack3-trustworthy-atoms/.venv/Scripts/python   # bin/python on Linux/macOS
D=../repos/DL4EM_michack3-trustworthy-atoms/data/prepared

# data (starter CLI)
$PY -m atoms_challenge.cli download --kind ladder --allow-large
$PY -m atoms_challenge.cli prepare --kind ladder --allow-large \
    --source data/raw/simulated_SSIM_test_set.pkl --out data/prepared/ladder-500

# confidence and accept rule
$PY extract.py --data $D/ladder-500 --split validation --out out/ladder500-val
bash run_ladder500.sh
$PY compare.py ../repos/DL4EM_michack3-trustworthy-atoms/outputs/ladder500-test out/ladder500-test
$PY accept_rule.py out/ladder500-val out/ladder500-test out/accept_rule.csv

# precision: Cramér-Rao bound, joint fit, calibrated error bars
$PY run_crlb.py --data $D/ladder-500 --split test --every 4 \
    --starter ../repos/DL4EM_michack3-trustworthy-atoms/outputs/ladder500-test --out out/crlb-ladder500-test-every4
$PY run_mle.py --data $D/ladder-500 --split validation --out out/mle-ladder500-val
$PY run_mle.py --data $D/ladder-500 --split test --out out/mle-ladder500-test
$PY errorbars.py out/mle-ladder500-val out/mle-ladder500-test

# denoiser audit, digital twin, agent
$PY denoise_audit.py --data $D/ladder-30 --split test --out out/audit-ladder-30
$PY twin_study.py
$PY twin_agent.py

# figures, explorer, agent animation
$PY make_figures.py && $PY make_figures.py --panels --dark && $PY make_hero.py
$PY make_pipeline.py light && $PY make_pipeline.py dark && $PY make_twin_figs.py light && $PY make_twin_figs.py dark
$PY explorer/build_explorer.py
$PY make_agent_anim.py && $PY make_report_figs.py
```

Predictions follow the challenge format (`image_id,x,y,confidence,image_confidence`, plus `method`) and are
scored with the starter's own `atoms_challenge.cli evaluate`.

## Credits

Everything in this repository was written during the hackathon. It builds on:

- **Starter kit and detector:** [DL4EM/michack3-trustworthy-atoms](https://github.com/DL4EM/michack3-trustworthy-atoms)
  (MIT). We use its data preparation, its baseline finder unchanged, and its `evaluate` scorer.
- **Data:** ParticleLocSeg, H. Eliasson, "Model Weights and Data", Zenodo (2024),
  [doi:10.5281/zenodo.10887716](https://doi.org/10.5281/zenodo.10887716), CC BY 4.0; associated paper
  H. Eliasson and R. Erni, npj Comput. Mater. (2024), [doi:10.1038/s41524-024-01360-0](https://doi.org/10.1038/s41524-024-01360-0).
  The synthetic dose ladders are generated by the starter from this source.
- **Digital twin:** TEM-view, R. dos Reis (2026), [doi:10.5281/zenodo.24124292](https://doi.org/10.5281/zenodo.24124292),
  run through the [hackathon kit](https://github.com/Advanced-EM/TEM-view-hackathon-2026) under its hackathon license.
  `sim/` holds noise-free frames we generated with it; the shot noise and scan blur are ours.
- **Methods we rely on:** J. Immerkær, "Fast noise variance estimation", CVIU 64, 300 (1996);
  C. J. Clopper and E. S. Pearson, Biometrika 26, 404 (1934); split-conformal calibration as in
  A. N. Angelopoulos and S. Bates, [arXiv:2107.07511](https://arxiv.org/abs/2107.07511).

## Notes

- The starter's `download.py` fails on Windows: it checks and renames the file while the temporary file is
  still open. Our local copy closes the file first; the checksum check is unchanged.
- On Windows the TEM-view kit needs `PYTHONUTF8=1`.

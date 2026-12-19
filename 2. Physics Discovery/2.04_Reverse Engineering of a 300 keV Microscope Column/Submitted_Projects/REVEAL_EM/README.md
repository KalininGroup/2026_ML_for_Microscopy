<div align="center">

# REVEAL-EM

### Making the invisible measurable

**Failure-aware inverse electron optics: recovering 18 hidden electron-optical parameters from camera images**

*Machine Learning for Microscopy Hackathon 3 · Challenge 2.4 · Titan Column L1*

[![Release](https://img.shields.io/badge/frozen_release-52a634c-D4AF77?style=flat-square)](SOURCE_MANIFEST.json)
[![Held-out mean score](https://img.shields.io/badge/held--out_mean_score-0.5342-D4AF77?style=flat-square)](HELDOUT_RESULTS.json)
[![Acquisitions](https://img.shields.io/badge/acquisitions-146_%2F_3000-4D3228?style=flat-square)](HELDOUT_RESULTS.json)
[![Python](https://img.shields.io/badge/python-3.11-141414?style=flat-square)](REPRODUCIBILITY.md)
[![License](https://img.shields.io/badge/license-Apache--2.0-650F20?style=flat-square)](LICENSE)

[Film](#scientific-film) · [Results](#-evidence-at-a-glance) · [Method](#-how-it-works) · [Reproduce](#-reproduce) · [Limitations](#-limitations) · [Attribution](#-attribution)

</div>

---

## Scientific film

<div align="center">

[![Watch the REVEAL-EM scientific film on YouTube](https://img.shields.io/badge/YouTube-Watch%20REVEAL--EM%20Scientific%20Film-650F20?style=for-the-badge&logo=youtube&logoColor=F5F0E6)](https://youtu.be/hV07BhBbfp0)

**[REVEAL-EM | Physics-Informed Electron Microscopy | MicHack3 Scientific Research](https://youtu.be/hV07BhBbfp0)**

</div>

The cinematic research presentation introduces the inverse electron-optics problem, image-derived physical observables, robust parameter estimation, acquisition-efficient recovery protocol, held-out simulation results and the limits of practical identifiability. It is a companion to the frozen scientific release, not a separate validation experiment.

- [Watch the research film](https://youtu.be/hV07BhBbfp0)
- [Download the two-page scientific report (PDF)](docs/REVEAL-EM_Scientific_Report_MicHack3_Challenge_2.4.pdf)
- [Explore the interactive research POC repository](https://github.com/othmanayari049-wq/reveal-em-poc)
- [Access the frozen public scientific release](https://github.com/othmanayari049-wq/REVEAL-EM-Scientific/tree/07b22b211469e52e9fa026d1b7839282ba51a701)

---

## ✦ The question

> *What can an image reveal about the instrument that created it?*

A transmission electron microscope's projection column is set through **nominal** settings. The physical state behind those settings (lens strengths, field widths, axial positions, deflector responses) is hidden. Different configurations can produce nearly identical images, so calibration is an **inverse problem**. The measurements available are indirect, limited by a fixed budget and sometimes ambiguous.

**REVEAL-EM** asks how much of the instrument can be inferred from its own camera images. It recovers the hidden state of a **simulated Titan 300 projection column**:

<div align="center">

| | Elements | Parameters each | Total |
|:--|:--|:--:|:--:|
| Lenses | diffraction · intermediate · projector 1 · projector 2 | 3 | 12 |
| Image deflectors | upper · lower | 3 | 6 |
| | | | **18** |

</div>

It returns every estimate with a provisional uncertainty and an explicit identifiability label: `well`, `coarse` or `not`.

---

## ◆ Evidence at a glance

Five **predeclared, held-out, simulated practice seeds**. There was one attempt per seed and no tuning after the solver was frozen.

<div align="center">

| Practice seed | Aggregate score | Accuracy | Interval | Images used |
|:--:|--:|--:|--:|--:|
| 101 | 0.485 | 0.467 | 0.511 | 146 |
| 103 | 0.613 | 0.612 | 0.615 | 146 |
| 107 | 0.564 | 0.538 | 0.604 | 146 |
| 109 | 0.512 | 0.443 | 0.614 | 146 |
| 113 | 0.497 | 0.428 | 0.601 | 146 |
| **Mean** | **0.5342** | **0.4976** | **0.5890** | **146** |

</div>

- **5 / 5** runs completed. All five took the automatic recovery route after the baseline's feature-count gate.
- **146 of 3,000** permitted acquisitions per run (**4.87 %** of the budget); 730 in total.
- Every record carries its submission hash and run identifier in [`HELDOUT_RESULTS.json`](HELDOUT_RESULTS.json). Job links may require account access.

<details>
<summary><b>Retrospective comparison with a fixed-nominal control</b> (post hoc, descriptive)</summary>

<br>

After the solver was frozen, a control was scored on the same five seeds. It submits the public nominal prior as the estimate, uses no images and involves no tuning of V1 ([control job](https://huggingface.co/jobs/f6oxc/6b23b3b4ecc075d8acb8d346); may require account access).

| Seed | 101 | 103 | 107 | 109 | 113 | Mean |
|:--|--:|--:|--:|--:|--:|--:|
| Frozen V1 | 0.485 | 0.613 | 0.564 | 0.512 | 0.497 | **0.5342** |
| Fixed-nominal control | 0.358 | 0.427 | 0.420 | 0.347 | 0.391 | **0.3886** |

V1 scored above the control on all five seeds. The difference of means is 0.1456, about 37.5 % relative to the control. With n = 5 this is a **descriptive comparison, not a statistically established superiority claim**, and it compares only against this project's own baseline.

</details>

> [!IMPORTANT]
> The aggregate score is the challenge's **practice score (0–1)**. It is not classification accuracy, not a percentage of parameters recovered, not a secret-leaderboard result and not physical validation.

---

## ⚙ How it works

```mermaid
flowchart TD
    A["Camera images<br/>(authorized L1 server)"] --> B["Physical observables"]
    B --> B1["Fourier cross-grating<br/>magnification · rotation"]
    B --> B2["Beam-envelope<br/>width"]
    B --> B3["Differential steering<br/>image displacements"]
    B1 & B2 & B3 --> C["Measurement vector y"]
    C --> D{"Quality gate"}
    D -- pass --> E["Baseline joint MAP<br/>(92 images total)"]
    D -- known failure --> F["Bounded recovery<br/>survey 50 + steering 52"]
    F --> G["Differential-evolution<br/>initialisation"]
    G --> H["Robust bounded<br/>least squares"]
    E --> I["18 estimates<br/>± provisional σ<br/>+ identifiability labels"]
    H --> I
    I --> J["Hash-verified<br/>submission JSON"]
```

**1 · From images to information.** The solver does not fit raw pixels. It extracts complementary physical observables: Fourier-domain features of cross-gratings (magnification and rotation), beam-envelope widths, and image displacements under controlled deflector steering.

**2 · Physics-informed forward model.** The public ray-traced electron-optical model predicts those observables from candidate parameters.

**3 · Robust, bounded MAP estimation.** Parameters live in prior-normalised coordinates, and residuals pass through a pseudo-Huber robust loss with a Gaussian prior term:

$$
\theta = \mu + \sigma_{\text{prior}} \odot q, \qquad |q_i| \le 2.5
$$

$$
\hat q = \arg\min_q \; \tfrac12 \sum_i z(e_i)^2 + \tfrac12 \lVert q \rVert^2,
\qquad z(e) = e\sqrt{\frac{2}{\sqrt{1 + (e/2.5)^2} + 1}}
$$

**4 · Measuring with purpose.** The baseline uses 44 frames (92 in total if it succeeds). Known scientific-quality or initialisation failures trigger a bounded recovery survey (50) and steering measurements (52): 44 + 50 + 52 = **146**. The maximum planned automatic route is 194 images; recovery-only uses 102. Unknown software failures stop the run rather than spend budget.

**5 · Knowing what remains unknown.** Local uncertainty comes from the Gauss–Newton posterior approximation:

$$
\Sigma_q \approx \left(I + J^\top J\right)^{-1}, \qquad
\sigma_i = \max\!\left(\sigma_{\text{prior},i}\sqrt{(\Sigma_q)_{ii}},\; 0.5\,\sigma_{\text{prior},i}\right)
$$

Each parameter is labelled `well` (ratio < 0.1), `coarse` (< 0.5) or `not` identifiable, so weakly constrained combinations are reported, not hidden.

> [!NOTE]
> The frozen solver is a **deterministic, physics-informed numerical estimator** (differential evolution plus bounded robust least squares). It is not a neural network and contains no embedded AI model.

---

## ▶ Reproduce

**Source pin:** `52a634c1e9db3bcde73d38ecae33639e369b8e31`. The 16 Python files are the exact benchmarked Git blobs, recorded with SHA-1 and SHA-256 in [`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json).

**Offline verification** needs no server, no acquisitions and only the Python standard library:

```bash
python verify_release.py
# PASS: 16 source hashes and syntax; five benchmark records; arithmetic; 146/3000 = 4.8667%
# No simulator connection, scoring or acquisitions performed.

python run_reveal_l1.py --help
```

**Inference** requires the pinned dependencies and an **authorized** L1 practice server. Read [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) first.

```bash
python run_reveal_l1.py              # preview: reports the plan, acquires nothing
python run_reveal_l1.py --execute    # fresh server only: 0 acquisitions, budget 3000
```

> [!WARNING]
> Only use `--execute` on a **new, isolated, authorized** server with zero acquisitions and a budget of 3000. The launcher never starts or restarts a server, never calls the scorer during inference and never requests hidden truth. Do not run Python in optimised mode (`-O`): the launcher relies on assertions.

<details>
<summary><b>Pinned upstream dependencies</b></summary>

<br>

| Component | Pin |
|:--|:--|
| [MLM3_Challenges](https://github.com/christophys/MLM3_Challenges/tree/7043f1dde98d5efa0c4d75bc4a541c51acc56750), `titan_column_L1` | `7043f1d` |
| [EDMORE](https://github.com/ben-mengz/EDMORE/tree/82263a15a1d7be477c970e7fa24680b154ec2aea) | `82263a1` |
| numpy · scipy · numba | `2.4.6` · `1.17.1` · `0.68.1` |

Upstream packages are obtained separately; none are bundled here. Proprietary Digital Twin or AutoScript wheels must not be redistributed.

</details>

---

## ▣ Repository layout

```text
REVEAL-EM-Scientific/
├── run_reveal_l1.py          # integrated launcher: baseline → bounded recovery, count and hash checks
├── verify_release.py         # offline integrity + benchmark-arithmetic verifier
├── l1_baseline/              # Fourier features, lens sweeps, joint MAP baseline (invoked by the launcher)
├── l1_recovery/              # recovery survey (DE), joint robust fit, spectral and upstream diagnostics
├── HELDOUT_RESULTS.json      # frozen five-seed benchmark ledger (hashes, run ids)
├── SOURCE_MANIFEST.json      # Git blob SHA-1 + SHA-256 for every benchmarked source file
├── REPRODUCIBILITY.md        # environment, authorized-server protocol, provenance
├── ATTRIBUTION.md            # upstream credits and licences
├── DISCLOSURE.md             # contributor and AI-assistance disclosure
└── LICENSE                   # Apache-2.0
```

---

## ⚠ Limitations

REVEAL-EM's evidence has clear boundaries:

- **Simulation only.** Results come from the public simulated practice environment. There is no physical-microscope validation.
- **Small sample.** Five seeds do not establish population reliability.
- **Provisional uncertainty.** Local uncertainties are approximations, and empirical coverage is **uncalibrated**.
- **Model discrepancy.** Some withheld contexts show substantial errors.
- **Practical identifiability.** Weak sensitivity and parameter correlations limit it.
- **Budget, not cost.** Using fewer acquisitions is **not** a demonstrated reduction in dose, instrument time, cost or energy.
- **Unverified environment.** The organiser's secret execution environment has not been verified.
- **Record, not replay.** Raw benchmark images and complete historical logs are not included. The ledger is a record, not a replay dataset.

---

## ✧ Attribution

**Developed by Mohamed Othman Ayari**, Computer Engineering Student, Qatar University, with the REVEAL-EM team. Full contributor credits are in [`DISCLOSURE.md`](DISCLOSURE.md).

- **Challenge 2.4 · Titan Column L1:** created by Christoph Koch, Manish Kumar and Meng Zhao ([official challenge](https://github.com/christophys/MLM3_Challenges/blob/7043f1dde98d5efa0c4d75bc4a541c51acc56750/titan_column_L1/README.md)).
- **EDMORE contributors**, including Christoph T. Koch and Hüseyin Çelik. See [`ATTRIBUTION.md`](ATTRIBUTION.md).
- **Hackathon:** [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/).
- **Research interface:** a [separate POC repository](https://github.com/othmanayari049-wq/reveal-em-poc). It is for visualisation only and is not the inference engine.

ChatGPT and Claude assisted research planning, software development, review and documentation. No upstream sponsorship or endorsement is implied.

### Citation

```bibtex
@software{reveal_em_2026,
  author  = {Ayari, Mohamed Othman and {REVEAL-EM team}},
  title   = {{REVEAL-EM}: Failure-aware inverse electron optics for hidden-parameter recovery},
  year    = {2026},
  url     = {https://github.com/othmanayari049-wq/REVEAL-EM-Scientific},
  note    = {Frozen release 52a634c; Machine Learning for Microscopy Hackathon 3, Challenge 2.4}
}
```

---

<div align="center">

**Physics. Evidence. Reproducibility.**

<sub>Original code released under the <a href="LICENSE">Apache-2.0 licence</a>. Upstream component terms remain applicable.</sub>

</div>

<div align="center">

<img src="docs/assets/banner.svg" alt="ChromaGuard: physics-guided colour correction and learned anomaly detection for self-driving labs" width="100%"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.11-00C8E8?style=for-the-badge&logo=python&logoColor=white&labelColor=07111F)](environment.txt)
[![NumPy](https://img.shields.io/badge/NumPy-2.3-36D9A0?style=for-the-badge&logo=numpy&logoColor=white&labelColor=07111F)](environment.txt)
[![OpenCV](https://img.shields.io/badge/OpenCV-headless-9B7DFF?style=for-the-badge&logo=opencv&logoColor=white&labelColor=07111F)](environment.txt)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-training_only-F6B754?style=for-the-badge&logo=scikitlearn&logoColor=white&labelColor=07111F)](train_detector_v03.py)
[![Inference](https://img.shields.io/badge/inference-CPU_only-EDF5FC?style=for-the-badge&labelColor=07111F)](releases/v0.12/filter.py)

**Machine Learning for Microscopy Hackathon 3 (2026)** · Hack the Microscope · AISCIA Qatar<br/>
SDL Digital Twin / Camera Filter Challenge

[**Method**](#how-it-works) · [**Results**](#results) · [**Live demo**](#interactive-digital-twin) · [**Quick start**](#quick-start) · [**International report (PDF)**](docs/ChromaGuard_International_Scientific_Report.pdf) · [**Team**](#team)

</div>

<br/>

> **Self-driving labs make decisions from what their cameras see.** When the light changes, the same paint looks like a different paint, and a single glare spot or obstruction can make a well lie. ChromaGuard corrects the colour using physics the image itself can verify, then uses a learned detector to name the wells that can't be trusted.

<br/>

<table align="center">
<tr>
<td align="center" width="25%"><h2>−29.0%</h2><sub>competition score vs. official starter<br/><i>hard mode, seed 17</i></sub></td>
<td align="center" width="25%"><h2>0.994</h2><sub>anomaly-detection F1<br/><i>hard mode, seed 17</i></sub></td>
<td align="center" width="25%"><h2>31,320</h2><sub>labelled well examples<br/><i>from 435 public photographs</i></sub></td>
<td align="center" width="25%"><h2>12</h2><sub>documented iterations<br/><i>negative results kept</i></sub></td>
</tr>
</table>

<br/>

## The problem

In an autonomous paint-mixing laboratory, a robot photographs a 24-well plate and decides whether each new mixture matches its target colour. The decision is only as good as the photograph, and three things corrupt it:

| | What goes wrong | Why it matters |
|:--:|---|---|
| **1** | **Illumination drift.** Light colour, exposure and spatial gradients shift every pixel. | The challenge itself reports the *same recipe* drifting by about **3.6 / 5.0 / 3.5 ΔE00** (green / orange / blue) between a reference and a later batch.¹ |
| **2** | **Local artefacts.** Specular glare and physical obstructions hit individual wells. | One corrupted well can send the optimiser in the wrong direction. |
| **3** | **Real chemistry.** Pigment settling and genuine recipe differences also change colour. | A correction that "fixes" everything would erase the signal the lab is trying to measure. |

ChromaGuard's job is to remove **(1)**, flag **(2)**, and leave **(3)** untouched.

<sub>¹ Figures reported in the challenge narrative, not ChromaGuard evaluation scores.</sub>

## How it works

<img src="docs/assets/pipeline.svg" alt="ChromaGuard pipeline: input, global calibration, adaptive illumination, learned detector, output" width="100%"/>

**Inputs:** one RGB photograph, the plate's 24-well geometry, and the known white-plastic reference. **Outputs:** a corrected RGB image and the list of unreliable wells. Nothing else: no recipes, no target colours, no filenames or timestamps, no hidden data.

<table>
<tr>
<td width="33%" valign="top">

#### Physics first
The bare white plastic is a colour reference the camera sees in every frame. **v0.4** fits robust per-channel gains to it, which corrects colour cast and exposure without touching the relationships *between* wells.

</td>
<td width="33%" valign="top">

#### Self-validating correction
**v0.12** models spatial light fall-off as a regularised log-RGB field. Before using it, ChromaGuard hides each reference patch in turn and checks whether the field *predicts* it. If the evidence is weak, it falls back to the global correction automatically.

</td>
<td width="33%" valign="top">

#### Learned trust
**v0.3** describes each well with **33 absolute + 33 relative** appearance features and scores it with **96 Extra Trees** (threshold 0.625). The model ships as compressed NumPy arrays, so inference needs no scikit-learn.

</td>
</tr>
</table>

## Results

All numbers come from the **official challenge evaluator, unmodified**, on the 435 public photographs. Lower score is better.

<img src="docs/assets/results.svg" alt="Benchmark results: panel A, hard seed 17, starter 6.848 to v0.3 4.860; panel B, hard seed 877477, v0.4 7.21 to v0.12 7.01" width="100%"/>

<details>
<summary><b>Exact numbers, scoring formula and training evidence</b></summary>
<br/>

**Official score** (Kept and Flags as fractions):

```math
\text{Score} = \text{Match} + \tfrac{1}{2}\,\text{Stable} + 20\cdot\max(0,\ 0.85-\text{Kept}) + 2\,(1-\text{Flags})
```

*Match*: ΔE00 between an exact target recipe and its reference. *Stable*: 95th-percentile ΔE00 for the same liquid later. *Kept*: share of genuine between-recipe colour differences preserved (≥ 85 % required). *Flags*: F1 of the anomalous wells named.

| Seed (hard mode) | Method | Score | Match | Stable | Kept | Flags F1 |
|---|---|--:|--:|--:|--:|--:|
| 17 | Official starter | 6.848 | 2.580 | 4.535 | 105.1 % | 0.000 |
| 17 | v0.1 spatial + rules | 6.073 | 2.908 | 4.618 | 105.2 % | 0.572 |
| 17 | v0.2 conservative hybrid | 5.502 | 2.580 | 4.535 | 105.1 % | 0.673 |
| 17 | **v0.3 learned** | **4.860** | 2.580 | 4.535 | 105.1 % | **0.99373** |
| 877477 | v0.4 robust global | 7.21 | 4.98 | 4.44 | 105 % | 1.00 |
| 877477 | v0.11 optical reflection | 7.21 | 4.98 | 4.44 | 105 % | 1.00 |
| 877477 | **v0.12 adaptive illumination** | **7.01** | **4.82** | **4.36** | 105 % | 1.00 |

Seed 877477 values are shown at the evaluator's two-decimal display precision; 641 anomalous wells were planted. Exact terminal output: [`results/v12_seed877477.txt`](results/v12_seed877477.txt). Every run we recorded, including rejected ones: [`results/local_benchmarks_transcribed.csv`](results/local_benchmarks_transcribed.csv).

**Detector training (v0.3)**

| Aspect | Detail |
|---|---|
| Data | 435 photographs in 6 groups → 31,320 well examples, 1,333 positives |
| Augmentation | seeds 31 and 47 |
| Validation | 3-fold, **group-disjoint** (whole experimental sets held out) |
| Hard out-of-fold | F1 **0.9792** · precision 0.9922 · recall 0.9666 |
| Plain out-of-fold | F1 **0.1739**: generalisation to real, un-augmented anomalies is **not** established |
| Model SHA-256 | `4085fe3296cadd554d02ac83e64985e526f1b6dbaeb55ed62ae9a34638932f43` (identical in v0.4, v0.11, v0.12) |

</details>

## Interactive digital twin

<div align="center">
<img src="docs/media/ChromaGuard_Web_POC_preview.png" alt="ChromaGuard Research Studio: live digital twin with raw and corrected plates, well inspector and detection metrics" width="100%"/>
</div>

**ChromaGuard Research Studio** is a zero-dependency, single-file web app that lets anyone *play* with the problem: push the colour cast, exposure, light gradient and sensor noise, inject glare or an obstruction into any well, and watch the correction and detection respond pixel by pixel.

- **Digital twin:** side-by-side, wipe-compare and error-map views with per-well inspection
- **Experiments:** run 12 seeded scenarios, replay any of them, export CSV / JSON / PNG
- **Research evidence:** the real benchmark results above, clearly separated from simulation
- **Real-model mode (optional):** a loopback-only server runs the genuine v0.3 filter on your own image

```bash
# No install: just open it
demo/index.html            # Chrome or Edge

# If your browser blocks local files
cd demo && python server.py   # then open http://127.0.0.1:8765
```

> [!NOTE]
> The browser engine is a transparent, independent simulation (reference-pixel correction plus a heuristic detector). It is **not** the trained Extra Trees model and does not control a physical lab. Full guide: [`demo/README.md`](demo/README.md) · Download: [`ChromaGuard_Quantum_Nexus_Web_POC.zip`](demo/ChromaGuard_Quantum_Nexus_Web_POC.zip)

## Quick start

**Score a frozen release with the official evaluator** (no training needed):

```bash
git clone https://github.com/othmanayari049-wq/ChromaGuard-Qatar.git
cd ChromaGuard-Qatar
git clone https://github.com/souhilsid/SDL-Filter-Challenge.git upstream
git -C upstream checkout 617aba9483675c3026c67c63ec2cb3aaa80d97ef   # commit recorded in PROVENANCE.txt
python -m pip install -r upstream/requirements.txt opencv-python-headless

cd upstream
python evaluate.py ../releases/v0.4/ChromaGuard_v04_robust_global_submission.zip --hard --seed 877477
python evaluate.py ../releases/v0.12/ChromaGuard_v12_Adaptive_Illumination.zip   --hard --seed 877477
```

<details>
<summary><b>Retrain the detector and reproduce v0.3 from scratch</b></summary>
<br/>

```bash
python -m pip install scikit-learn
python train_detector_v03.py --upstream upstream --seeds 31 47 --workers 2
python benchmark_v03.py --mode hard --seeds 17 --candidates learned --out reproduction.json
```

The public dataset comes from the upstream challenge kit and is not redistributed here. Each release ZIP holds `filter.py` and `detector_v03.npz` at its root. Pinned versions: [`environment.txt`](environment.txt).

</details>

## Releases

| Package | What it is | Status | Evidence |
|---|---|---|---|
| [**v0.12** Adaptive Illumination](releases/v0.12/ChromaGuard_v12_Adaptive_Illumination.zip) · [source](releases/v0.12/filter.py) | Self-validating spatial correction + v0.3 detector | Latest candidate | 7.21 → 7.01 on one matched hard seed |
| [**v0.4** Robust Global](releases/v0.4/ChromaGuard_v04_robust_global_submission.zip) · [source](releases/v0.4/filter.py) | Plastic-reference global calibration + v0.3 detector | Conservative fallback | Improved hard seeds 101 and 211 |
| [**v0.3** Learned](ChromaGuard_learned_submission.zip) | Starter white balance + learned detector | Established package | 6.848 → 4.860 on hard seed 17 |

Byte-level SHA-256 hashes for every archived file are listed in [`RESULTS_UPDATE_MANIFEST_SHA256.json`](RESULTS_UPDATE_MANIFEST_SHA256.json) and [`MANIFEST_SHA256.csv`](MANIFEST_SHA256.csv).

## Development journey

We tried twelve ideas. Most of them didn't work, and we kept all of them.

<details>
<summary><b>v0.1 → v0.12: what we tried, what we kept, what we rejected</b></summary>
<br/>

| Version | Idea | Outcome |
|---|---|---|
| v0.1 | Spatial normalisation + hand-engineered flags | Hard 6.073 vs 6.848, but plain mode worsened and one run timed out |
| v0.2 | Hybrid starter calibration + anomaly rules | Conservative hybrid 5.502, F1 0.673 |
| **v0.3** | **Learned detector on starter white balance** | **4.860, F1 0.994: established package** |
| **v0.4** | **Robust global plastic-reference correction** | **Improved hard seeds 101 and 211: packaged** |
| v0.5 | Linear-light response | Failed on both hard seeds 307 and 419: rejected |
| v0.6 | Exposure / chromatic gain alternatives | Worse on hard 523 and 631: rejected |
| v0.7 | Highlight headroom compression | Mixed across seeds: rejected |
| v0.8 | Learned colour-response mapping | Mixed group-held-out diagnostics: not adopted |
| v0.9 | External colour-chart calibration | No measured chart data available: kit only |
| v0.10 | Multi-reference learned correction | No candidate passed screening |
| v0.11 | Conservative optical reflection correction | Same score as v0.4 (7.21): no gain |
| **v0.12** | **Self-validating spatial illumination** | **7.21 → 7.01 on matched seed: latest candidate** |

Full record with diagnostics: [`results/DEVELOPMENT_HISTORY.md`](results/DEVELOPMENT_HISTORY.md)

</details>

## Scientific integrity

We would rather be believed than be impressive.

<table>
<tr>
<th width="50%">✅ What we claim</th>
<th width="50%">❌ What we do not claim</th>
</tr>
<tr>
<td valign="top">

- Same-seed improvements measured with the **unmodified** official evaluator
- A learned detector that generalises across **held-out experimental groups** under augmentation
- A filter that uses **only** the current image, the plate geometry and the plastic reference
- Every result traceable to a transcript, a CSV row or a hashed file

</td>
<td valign="top">

- A hidden-leaderboard rank or a live-robot result
- That v0.12 beats v0.4 in general (one matched seed so far)
- Robust detection of real, un-augmented anomalies (plain OOF F1 is 0.17)
- That the web demo is a validated lab deployment: it is a simulation
- "Perfect" detection: F1 of 1.00 is a rounded display value

</td>
</tr>
</table>

Augmentation seeds reuse the same underlying photographs, so they are not independent test images. Clipped channels (mean red-channel saturation of ~99 % in one orange stability series) carry no recoverable information and are not "corrected" by lookup.

## Repository map

```text
ChromaGuard-Qatar/
├── releases/            Frozen, evaluator-ready packages (v0.4, v0.11, v0.12)
├── ChromaGuard_learned_submission.zip   Established v0.3 package
├── demo/                ChromaGuard Research Studio (single-file web app + optional model server)
├── docs/                Technical reports (PDF / DOCX), slide deck, media, README assets
├── results/             Development history, transcribed benchmarks, diagnostic tables
├── experiments/         v0.4 – v0.10 experiment scripts and calibration kit
├── variants*/           Historical candidate filters from v0.1 – v0.3
├── train_detector_v03.py · benchmark*.py · filter*.py   Training, benchmarking, historical filters
└── PROVENANCE.txt · *MANIFEST_SHA256*  Upstream commit, model hash, file hashes
```

## Documentation & media

| Resource | Links |
|---|---|
| Technical report | [**International scientific report (latest v0.12)**](docs/ChromaGuard_International_Scientific_Report.pdf) · [Illustrated two-page report (v0.3)](docs/ChromaGuard_Illustrated_Technical_Report_v03.pdf) · [text version](docs/ChromaGuard_Technical_Summary.pdf) · [DOCX](docs/ChromaGuard_Technical_Summary.docx) |
| Slides | [Presentation deck](docs/ChromaGuard_Presentation.pptx) |
| Video | [**Final international scientific film (120 s, v0.12)**](docs/media/ChromaGuard_International_Scientific_Film_Final.mp4) · [Direct playback](https://cdn.jsdelivr.net/gh/othmanayari049-wq/ChromaGuard-Qatar@main/docs/media/ChromaGuard_International_Scientific_Film_Final.mp4) · [Earlier international version](docs/media/ChromaGuard_International_Scientific_Film.mp4) · [114-second local pitch](docs/media/Quantum_Nexus_ChromaGuard_Local_114s.mp4) (v0.3 results) |
| Screenshots | [Digital twin](docs/media/ChromaGuard_Web_POC_preview.png) · [Synthetic experiments](docs/media/ChromaGuard_experiments_preview.png) · [Measured evidence](docs/media/ChromaGuard_evidence_preview.png) |
| Reviewer guide | [International handoff and claim checklist](docs/INTERNATIONAL_HANDOFF.md) |
| Earlier READMEs | [v0.1](README_v01.md) · [v0.2](README_v02.md) · [v0.3](README_v03.md) |

## Team

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="demo/assets/quantum-nexus-logo.svg">
  <img src="docs/assets/quantum-nexus-logo-light.svg" alt="Team Quantum Nexus" width="300"/>
</picture>
<br/><br/>

| | Name | Discipline |
|:--:|---|---|
| **First author** | **Mohamed Othman Ayari** | Computer Engineering · Qatar University |
| Co-author | Mohamed Othman Awsat Ayari | Computer Science |
| Co-author | Ahmed Othman Ayari | Science |

</div>

## Acknowledgements

Original data, baseline normalisation and the official scorer come from the [SDL Filter Challenge](https://github.com/souhilsid/SDL-Filter-Challenge) kit. Problem statement and rules: [AISCIA Microscopy Hackathon](https://challenge.aiscia.com/microscopy-hackathon-1). Submission guidelines: [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/submissions/).

<details>
<summary><b>Cite this work</b></summary>

```bibtex
@software{ayari2026chromaguard,
  title  = {ChromaGuard: Physics-Guided Colour Correction and Learned Anomaly Detection for Self-Driving Laboratories},
  author = {Ayari, Mohamed Othman and Ayari, Mohamed Othman Awsat and Ayari, Ahmed Othman},
  year   = {2026},
  note   = {Team Quantum Nexus. Machine Learning for Microscopy Hackathon 3},
  url    = {https://github.com/othmanayari049-wq/ChromaGuard-Qatar}
}
```

</details>

<br/>

<div align="center">
<sub>Built in Qatar 🇶🇦 by <b>Team Quantum Nexus</b> · <i>Trust every pixel.</i></sub>
</div>

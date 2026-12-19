<div align="center">

# MicroRestore

### Trust the Fill — uncertainty-aware inpainting for AFM, PFM, KPFM and STEM

**Microscopy Hackathon 2026 · Challenge 1.27 (Kalinin Group, UTK)**

[**Live demo**](https://microrestore-frontend.vercel.app/) · [**Write-up**](WRITEUP.md) · [API health](https://microrestore-backend.vercel.app/api/health) · [Challenge](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.27_Trust%20the%20Fill%20-%20Uncertainty-Aware%20Inpainting%20of%20AFM%2C%20PFM%2C%20KPFM%20and%20STEM%20Images) · [Scoring server](https://huggingface.co/spaces/adityaraghavan98/mic-hackathon-1.27-scoring)

![Node.js 24](https://img.shields.io/badge/Node.js-24-3c873a) ![React 19](https://img.shields.io/badge/React-19-0e7490) ![TypeScript](https://img.shields.io/badge/TypeScript-7-1e3a8a) ![Tests](https://img.shields.io/badge/tests-94%20passing-15803d) ![Images scored](https://img.shields.io/badge/official%20images-122%2F122-c2410c)

</div>

> **MicroRestore does not invent pixels.** It reconstructs what the measured data support and tells you, pixel by pixel, where you can trust the fill and where it is guessing.

Scanning microscopes lose data all the time: lines are skipped for speed, scans stop early, and tip changes or dirt leave holes. MicroRestore fills the missing pixels of real AFM, PFM, KPFM and HAADF-STEM images. For every image it returns a **mean** reconstruction, a calibrated **per-pixel standard deviation (σ)** and a **reliability map**. It runs on all six types of missing data and all 122 challenge images, scored against the hidden ground truth on the official server.

---

## Results on the official server

All 122 masked images (AFM height 21, PFM amplitude 21, topography 51, KPFM 10, HAADF-STEM 19), scored on the hidden ground truth. Mean over the five datasets:

| Method | NRMSE ↓ | PSNR ↑ | SSIM ↑ | Pearson ↑ | CRPS ↓ | Calib. error ↓ | Coverage 90 % (→ 0.90) |
|---|---|---|---|---|---|---|---|
| v1 local interpolation + calibrated σ | 0.061 | 27.99 | 0.689 | 0.747 | 0.0335 | 0.039 | 0.892 |
| v2 structure-aware (AR / Fourier) | 0.057 | 28.44 | 0.698 | 0.778 | 0.0311 | 0.036 | 0.889 |
| **v3 MicroRestore (final)** | **0.055** | **29.43** | **0.713** | **0.786** | **0.0300** | 0.039 | **0.890** |

- **Calibrated.** The truth falls inside our ±1.645 σ band for **89.0 %** of the missing pixels; the target is 90 %.
- **σ ranks risk.** Keeping only the 10 % of pixels with the lowest σ lowers the error from 0.055 to **0.035**.
- **Better than simple baselines.** On 714 local runs with 95 % confidence intervals, v3 reaches NRMSE 0.054, against nearest 0.082, linear 0.059 and biharmonic 0.057.

Per mask type, per dataset and the full uncertainty check are in the [write-up](WRITEUP.md#3-results-per-mask-type-and-dataset-official-v3-final).

---

## Examples

Real challenge images. Each panel shows the **masked input** (missing pixels in blue) · **reconstructed mean** · **σ** (warm = less certain, grey = measured).

| Missing data | Panel |
|---|---|
| **Scan lines** · PFM amplitude | ![scan lines](docs/images/examples/scan_lines.png) |
| **Random lines** · AFM height | ![random lines](docs/images/examples/random_lines.png) |
| **Large regions** · AFM height | ![lakes](docs/images/examples/lakes.png) |
| **Small holes** · topography | ![blobs](docs/images/examples/blobs.png) |
| **Dropped pixels** · KPFM | ![dropped pixels](docs/images/examples/dropped_pixels.png) |
| **Scan stopped early** · HAADF-STEM | ![cutoff](docs/images/examples/cutoff.png) |

In the last row the lattice is continued into the unscanned area, and σ grows with the distance to the last measured line.

### Official error maps (HAADF-STEM)

The scoring server returns, per mask type: masked input · ground truth · our mean · |error| · our σ · |error| / σ. Values of |error| / σ well above 2 would mean an over-confident method. Ours stay mostly below 2, with coverage 0.85–0.92 in every row.

![Official STEM error maps](docs/images/official-error-map-stem.png)

---

## How it works

```mermaid
flowchart LR
    A[Masked image<br/>+ mask] --> B{Type of<br/>missing data}
    B -- scan stopped early --> C[Forecast along the scan<br/>AR · 2-D linear · lattice translations]
    B -- holes / lines / pixels --> D[Fill candidates<br/>edge-directed · biharmonic · Fourier]
    C --> E[Self-validation<br/>hide measured pixels in the<br/>shape of the real mask]
    D --> E
    E --> F[Best filler + blend weights]
    E --> G[Per-image σ calibration]
    F --> H[Mean image]
    G --> I[σ map]
    I --> J[Reliability map<br/>reliable · caution · unreliable]
```

1. **Measured pixels are never changed.** Only the missing pixels are estimated, and the hidden values are never read, not even to normalise.
2. **Physics-aware fillers.**
   - Edge-directed interpolation keeps PFM domain walls and grain boundaries sharp.
   - A biharmonic fill gives smooth, realistic surfaces.
   - Fourier sparsity continues periodic lattices.
3. **Scans that stopped early.** These are forecast line by line along the real scan axis:
   - autoregressive models, also on a de-noised history;
   - a ridge 2-D linear predictor;
   - a lattice-translation fill that copies the measured image along the shifts under which it repeats.
4. **Self-validation, the core idea.** The real mask is copied onto measured parts of the same image, and those pixels are hidden and predicted. This chooses the filler and its weights, and calibrates σ for that image, without ever seeing the answer.
5. **Uncertainty and reliability.** σ combines disagreement between fillers, distance to the nearest measurement and the empirical forecast error. Each missing pixel is then labelled *reliable*, *caution* or *unreliable*, and the web app warns when a reconstruction should not be used for scientific conclusions.

We also trained a global σ model (MLP, Gaussian NLL, cross-validated by image). It improved our local metrics but **worsened calibration on the official server**, so we left it out of the final method. Evidence beat intuition.

---

## The web app

**[microrestore-frontend.vercel.app](https://microrestore-frontend.vercel.app/)** works in English and Spanish.

| Challenge catalog | Your own image |
|---|---|
| ![Catalog](docs/images/app-catalog.png) | ![Upload](docs/images/app-upload.png) |
| Browse the 122 official images by modality, with their official mask. | Upload PNG, JPEG, TIFF, WebP or NPY. Choose a defect to simulate, or let NaN pixels define the holes. |

![Result](docs/images/app-result.png)

- **Maps.** Masked input, mean, σ and mask with synchronised zoom and pan and a shared cursor. Each map can be downloaded as PNG, the result as JSON.
- **Trust.** Reliability summary and plain-language warnings.
- **σ filter.** Hide or highlight the gaps above a σ threshold.
- **Benchmark.** Official scores, validation by mask type with baselines and confidence intervals, calibration curves and physical checks.
- **Gallery.** Best and worst cases.

---

## Where it fails

We report this honestly; details are in the [write-up](WRITEUP.md#5-where-it-fails).

| Case | What happens | Does σ warn? |
|---|---|---|
| Scan stopped early (`cutoff`) | Far from the last line, grains and domains cannot be predicted (NRMSE 0.113, SSIM 0.19) | Yes, σ grows with distance; coverage 0.89 |
| Large regions (`lakes`) | Walls and grain shapes are lost in the centre | Partly: σ is slightly over-confident (coverage 0.87) |
| HAADF-STEM | The fill is smoother than the real image; shot noise cannot be predicted pixel by pixel | Scale is right (coverage 0.89), but σ barely tracks the error |

| Large region in STEM | Scan stopped early in PFM |
|---|---|
| ![STEM lakes](docs/images/examples/fail_lakes_stem.png) | ![PFM cutoff](docs/images/examples/fail_cutoff_pfm.png) |

---

## Deliverables

| Asked by the challenge | Where |
|---|---|
| Mean + std for every masked image | [`output/imagenes_oficiales/<dataset>/<id>/`](output/imagenes_oficiales): `mean.npy`, `std.npy`, `masked.npy`, `mask.npy` and PNG panels |
| Official scores, overall and per mask type | [`backend/reto-127/official.json`](backend/reto-127/official.json) and the *Benchmark* tab |
| Check on the uncertainty | [WRITEUP.md §4](WRITEUP.md#4-uncertainty-check) and [`backend/reto-127/validation.json`](backend/reto-127/validation.json) |
| Physically plausible fills | Examples above, physical metrics in the Benchmark tab |
| Short write-up of the method and where it fails | [WRITEUP.md](WRITEUP.md) |

`mean.npy` and `std.npy` are float32 256 × 256 arrays in the units of the measurement (nm, V or counts). Measured pixels keep their value and have σ = 0.

---

## Reproduce

Requires Node.js 24. No Python, no GPU.

```bash
cd backend
npm ci
npm test                             # 94 tests
npm run official -- --structured     # reconstruct the 122 images and score them on the official server
npm run official:export              # write mean / std / panels to ../output/imagenes_oficiales
npm run validate                     # local protocol: 6 mask shapes × 122 images, baselines, σ checks
```

Run the web app locally:

```bash
cd backend && npm start              # API on http://127.0.0.1:3000
cd frontend && npm ci && npm run dev
```

Every push to `main` tests and deploys both projects to Vercel through GitHub Actions.

<details>
<summary>Repository layout</summary>

```text
backend/
  algorithms/   reconstruction (structure, inpainting, shift, biharmonic) and uncertainty (calibration, reliability, sigmaModel)
  validation/   local protocol, baselines, metrics, physical checks
  scripts/      official scoring client, exports, validation reports
  reto-127/     the 122 masked images and masks, result summaries
  api/          serverless REST endpoints (Vercel)
frontend/       React 19 + TypeScript + Tailwind CSS 4 web app
output/         deliverables: mean / std / panels for the 122 images
docs/images/    figures used in this README
```

| Stack | |
|---|---|
| Algorithm and API | Node.js 24 (ES modules), `sharp`, `fflate`; serverless on Vercel |
| Web | React 19, Vite 8, TypeScript, Tailwind CSS 4 |
| Scoring | Direct calls to the official Gradio API, sending only the values at missing pixels |

</details>

---

## Team

| Member | Role | Contribution |
|---|---|---|
| **Ariel Edmilzon Luna Tudela** | Developer | Web app (viewer, synchronised maps, trust filter, benchmark dashboards, bilingual UI); reconstruction logic and σ calibration; validation protocol, reliability map and official ablations |
| **Juan Diego Romero Claros** | Developer | Backend and REST API, image ingestion and mask generator, reconstruction algorithms (structure-aware fill, scan forecasting, lattice translations), scoring client, exports and deployment |
| **Jahzeel Barbara Rojas Suntura** | Presentation and pitch | Pitch and live presentation; documentation, slides and demo video |
| **Allison Noelia Tapia** | Documentation | Written deliverable, documentation, slides and demo video |

## Acknowledgements

Challenge, data and scoring server by **Aditya Raghavan** (UTK) and the **Kalinin Group**. The images come from DTMicroscope (Kalinin group), R. Liu and A. Raghavan, B. Slautin, N. Javanmardi and A. Houston (University of Tennessee, Knoxville). The complete reference images stay on the organizers' server.

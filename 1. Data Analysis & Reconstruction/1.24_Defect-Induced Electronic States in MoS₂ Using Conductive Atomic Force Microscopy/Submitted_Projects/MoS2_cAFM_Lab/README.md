# MoS₂ c-AFM Defect Tracker

**Live Demo:** https://mevikash.github.io/MoS2-cAFM-Lab/

A 100% client-side Vite + React + TypeScript workbench for tracking and spectroscopically analyzing bias-dependent defect states in monolayer/few-layer MoS₂ from conductive atomic force microscopy (c-AFM) stacks. Built for **UC Merced ML-SPM Hackathon 3 — Challenge 1.24: Defect-Induced Electronic States in MoS₂ Using Conductive Atomic Force Microscopy**.

---

## 4-Module Pipeline & App Views

| Workspace Tab | Pipeline Module & Capabilities |
| :--- | :--- |
| **IBW Studio** | **Module 0 — Raw `.ibw` Ingest:** Pure-TypeScript Igor Binary Wave (`.ibw` v2/v3/v5, little- & big-endian) 8-channel parser with axis-2 label verification, Latin-1 wave-note inspection, hysteresis-aligned Trace + Retrace averaging, ±20 nA local saturation auditing, 128×128 / 256×256 analysis grid selection, and a built-in synthetic 8-channel `.ibw` demo. |
| **Explorer** | **Module 2 — Master Maps & Interactive Tracking:** Global master projections (`Std. Dev`, `Max–Min`, `PCA PC1`, `DoG`) with exact drift-overlap masking, multi-scale Difference-of-Gaussians (DoG) defect detection, manual annulus probe placement, synchronized bias-series defect cutout montage (per-frame & shared-stack contrast), and live local \(I_{\text{diff}}(V)\) preview. |
| **Registration** | **Module 1 — Drift Correction:** Horizontal SPM line destriping, intra-voltage Scan 1 / Scan 2 phase cross-correlation (with empirical repeat-scan noise \(\sigma_{\text{repeat}}\)), chronological inter-voltage progressive registration with `ZSensor`/`Height` topography fallback and linear bandgap interpolation, 2D chronological \((\Delta x, \Delta y)\) drift-walk scatter, and Side-by-side / Blink / Difference / Swipe alignment checks. |
| **Spectroscopy** | **Module 3 — Local \(I\text{–}V\) & CNR:** Concentric annulus sampling (\(r_1\) core vs. \(r_2\text{–}r_3\) local terrace background), neighboring-defect exclusion, per-bias Scan 1/2 repeat uncertainty (`±SEM`), contrast-to-noise ratio (CNR) reliability flagging, 2D azimuthal radial profile heatmap \(I(r, V)\) / \(\Delta I(r, V)\), and forward-vs-reverse sweep hysteresis comparison. |
| **LDOS & Taxonomy** | **Module 4 — \(dI/dV\) & Clustering:** Uniform and non-uniform Savitzky–Golay \(dI/dV\) and normalized conductance, configurable/auto sub-gap window detection for mid-gap resonances, and standardized joint PCA + K-Means++ clustering with mean silhouette score. |
| **Log & Transfer** | Cross-dataset benchmark summary, morphology metrics, and semi-log / transfer inspection across 85 nm and 10 nm fields of view. |

Pipeline execution runs off the main thread in a Web Worker (`src/pipeline/pipeline.worker.ts`) with stale-request cancellation and a synchronous fallback. Figures export cleanly as `SVG` / `PNG`, and full session metadata (omitting raw pixel buffers) exports as `CSV` or `JSON` from the header.

---

## Raw `.ibw` Files vs. Bundled Reference PNGs

- **Bundled Reference PNGs (Datasets 1, 3, and 4):** Pre-cropped `256×256` lossless RGB `hot`-colormap exports included under `public/assets/aistudio/` for instant qualitative visual and tracking demos. Because each frame is independently auto-scaled, **PNG stacks are qualitative only** and do not preserve true physical current amplitudes across bias.
- **Raw Asylum Research `.ibw` Files (Recommended for Quantitative Analysis):** Download the `256×256×8` `.ibw` stacks from the UC Merced ML-SPM Hackathon 3 Box archive and drop them into **IBW Studio** to unlock physical current in `nA`, paired topography (`ZSensor`/`Height`) in `nm` for drift fallback across the bandgap, and ±20 nA amplifier-rail saturation guards. **Dataset 2** `.ibw` scans can be uploaded directly or loaded as a forward-vs-reverse comparison sweep against Dataset 1.
- **No `.ibw` files handy?** Click **Load Synthetic .ibw Demo (85 nm)** or **10 nm Demo** in **IBW Studio** to test the full physical-unit, topography-assisted pipeline immediately.

---

## Local Development & Verification

Requires **Node.js 20.19+ or 22.12+** (CI runs Node 22). No environment variables or API keys are required.

```bash
npm install      # Install dependencies
npm run dev      # Start Vite dev server at http://localhost:3000
npm run lint     # TypeScript type check (tsc --noEmit)
npm test         # Run unit tests (src/pipeline/*.test.ts)
npm run build    # Production build into dist/
```

---

## Exported Python (`igor2`) CLI

To reproduce the analysis outside the browser on raw `.ibw` directories, open **IBW Studio → Python (`igor2`) Repository** and download the generated Python project (configured with your active pipeline parameters):

```bash
pip install -r requirements.txt

# Primary: raw Asylum Research .ibw scans (physical nA + topography fallback)
python run_pipeline.py --ibw_dir "./ML-SPM Hackathon 3 Sets/Dataset 1/IBW" --out_dir ./results

# Fallback: reference PNG scans
python run_pipeline.py --data_dir "./ML-SPM Hackathon 3 Sets/Dataset 1/Images" --out_dir ./results
```

---

## Dataset & Challenge Credits

- **Challenge & Experimental Datasets:** UC Merced ML-SPM Hackathon 3 — Challenge 1.24 (*Defect-Induced Electronic States in MoS₂ Using Conductive Atomic Force Microscopy*), contributed by **Kevin Sutherland** and **Joshua R. Evans** (UC Merced).
- **Repository:** [mevikash/MoS2-cAFM-Lab](https://github.com/mevikash/MoS2-cAFM-Lab)

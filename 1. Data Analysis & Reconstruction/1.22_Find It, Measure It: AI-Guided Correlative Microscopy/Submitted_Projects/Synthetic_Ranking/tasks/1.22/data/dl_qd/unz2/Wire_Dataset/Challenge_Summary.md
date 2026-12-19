# Find It, Measure It: AI-Guided Correlative Microscopy

**Challenge Sponsor:** Quantum Design USA  
**Instrument:** FusionScope — Correlative SEM, EDS, and AFM  
**Challenge focus:** Use machine learning to find meaningful features, understand their contrast, and recommend the next measurement.

## Challenge Overview

Microscopy users spend time locating features of interest, distinguishing chemical contrast from surface morphology, and deciding which measurements will best characterize a sample.

This challenge explores how machine learning can combine secondary-electron (SE) images, backscattered-electron (BSD) signals, energy-dispersive X-ray spectroscopy (EDS), and atomic force microscopy (AFM) to identify features and plan efficient measurements.

**Our objective is to develop an AI-guided workflow that finds relevant features using rapid electron-microscopy measurements, then identifies where detailed AFM or EDS characterization would be most valuable.**

## Experimental Samples

### Two-phase brass alloy

The brass specimen contains two Cu–Zn alloy phases with subtle compositional differences and a distinctive inclusion visible across multiple channels. The dataset includes SEM secondary-electron imagery, four BSD quadrants, BSD composition and height reconstructions, AFM topography, Cu/Zn EDS maps, a point spectrum, and spectrum-imaging data.

### Phase-separated PS/LDPE polymer

The polymer sample extends the challenge to polymer domains and mechanical contrast. Its channels include SEM images, AFM topography, contact-mode and FIRE maps, four-quadrant BSD data, and EDS spectrum imaging with one spectrum per map pixel.

### Nb₃Sn superconducting wire

The wire dataset spans multiple scales: a 60 µm SE/AFM/EDS field with Cu, Nb, Sn, and Ta maps; a nested 20 µm AFM topography and phase field; and a separate 700 µm SE/EDS overview with C, N, O, Al, Si, Cu, Nb, and Sn maps.

## Measurement Workflow

1. **Survey the specimen:** Use SE and BSD images to locate boundaries, domains, inclusions, and surface features.
2. **Screen candidate regions:** Use EDS point spectra or maps to examine elemental contrast.
3. **Estimate surface geometry:** Compare BSD quadrant signals and saved height reconstructions with AFM topography.
4. **Select detailed measurements:** Recommend where AFM, EDS, or a higher-resolution scan will provide the most useful follow-up information.
5. **Correlate the evidence:** Relate morphology, composition, and mechanical response across the available channels.

## Machine-Learning Challenge

### Task 1 — Explain the contrast

Use SE, BSD, EDS, and AFM data to distinguish composition-related contrast from surface relief, including regions where multiple effects may contribute.

### Task 2 — Predict surface geometry

Use the four BSD quadrant signals to estimate surface slopes or height, then compare the results with AFM measurements and saved BSD reconstructions.

### Task 3 — Find features and recommend measurements

Given a request such as *“Find Cu-rich regions with notable surface relief and recommend where to measure roughness,”* locate candidate features, estimate their properties, rank them, and suggest follow-up measurements.

### Task 4 — Transfer the workflow across samples

Apply feature detection and measurement planning to the brass, polymer, and wire datasets. Describe which signals support each conclusion and how confidence changes across channels and scan scales.

## What Participants Receive

Each sample is provided in its own folder with curated open-format image and array exports, previews, and JSON metadata sidecars. The sidecars describe channel units, image dimensions, scan regions, saved coordinates, and acquisition details. Original FusionScope `.fsexp` experiments are included as optional full-data companions for participants who want to explore the complete saved experiments in compatible software. The open-format exports are sufficient for the challenge.

## Evaluation

Submissions can be assessed on feature detection and segmentation, EDS-supported material classification, agreement of predicted surface geometry with AFM data, quality of cross-modal reasoning, and the efficiency of recommended measurement plans. Participants should identify the evidence behind their conclusions and report uncertainty where channels do not give a clear answer.

## Long-Term Vision

The long-term goal is an intelligent microscope that responds to natural-language requests: it surveys a sample, finds candidate regions, determines which measurements are useful, and performs targeted characterization.

**The goal is to move from manually searching and scanning to a microscope that knows where to look and what to measure.**

This is a review draft for the challenge organizers.

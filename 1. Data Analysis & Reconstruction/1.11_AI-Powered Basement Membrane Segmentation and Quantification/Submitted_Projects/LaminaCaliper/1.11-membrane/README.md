# LaminaCaliper — Task 1.11: Basement membrane analysis
**Team MicroGirls:** Mariia Sierikova and Yasmina Siddiki (EPFL). See the [team section](../README.md#team) of the repository README.

**Automatic membrane localisation and quantitative measurement in transmission electron microscopy (TEM) images.**

LaminaCaliper is a research prototype for analysing basement membranes in electron micrographs. In the lung TEM images studied here, the annotated regions typically contain two dark boundaries separated by a brighter band. The tool locates these regions, measures the distance between the boundaries in nanometres, and highlights stretches that may deserve closer inspection.

The approach separates two distinct problems:

- **Localisation:** a small U-Net proposes a membrane centreline. An expert annotation or a manually drawn centreline can also be used.
- **Measurement:** a deterministic, non-trained algorithm analyses intensity profiles perpendicular to the centreline and estimates the separation between the two dark boundaries.

![Annotated lung TEM image and transverse intensity profiles for different native pixel sizes](figures/01_structure_is_real.png)

**Figure 1.** An example of an expert-annotated membrane region and the intensity profiles observed across the annotated regions at different pixel sizes. The two dark minima are visible in the finer images. The coarsest image (15.61 nm/px) does not reliably resolve this structure.

![Pipeline: where to measure is decided by the network, what is measured by a calibrated rule](figures/pipeline.png)

**Pipeline.** The network, an expert annotation or a manual tracing gives the centreline; a transparent, calibrated rule then measures the separation, and every position is marked as accepted or rejected.

> **Important:** The measured quantity is the apparent centre-to-centre distance between two dark boundaries, referred to throughout this project as **separation**. Its equivalence to anatomical basement membrane thickness has not been established. This is a research prototype, not a diagnostic device.

## Contents

- [What the tool provides](#what-the-tool-provides)
- [Install and run](#install-and-run)
- [Getting the data](#getting-the-data)
- [Using the application](#using-the-application)
- [Measurement and evaluation methods](#measurement-and-evaluation-methods)
- [Validation and results](#validation-and-results)
- [Limitations](#limitations)
- [Repository structure](#repository-structure)
- [Licence](#licence)

## What the tool provides

| Feature | Description |
| --- | --- |
| Automatic localisation | A small U-Net proposes a membrane centreline for lung TEM images. |
| Manual or expert localisation | Draw a centreline manually or use the centreline extracted from an available expert annotation. |
| Quantitative measurement | Estimate inter-boundary separation at regularly spaced positions along the selected line, calibrated in nanometres. |
| Measurement statistics | Median, arithmetic mean, harmonic mean, standard deviation and interquartile range for accepted measurements. |
| Quality assessment | Identify unreadable positions, locally increased or decreased separation, and possible structural interruptions. |
| Pixel-level mask | Reconstruct the region between the measured dark boundaries and compare it with the expert's annotation, where available. |
| Method comparison | Visualise the U-Net, ridge-filter method, hybrid method and expert reference centreline. |
| Export | Download individual lung measurements as CSV, the measured mask as PNG, and a one-page report as PDF or PNG. |
| Custom images | Load supported image formats and provide the pixel size or calibrate it using a scale bar. |
| Experimental one-band mode | Measure the width of a single dark band, illustrated on one kidney TEM image. |

### Relation to the hackathon objectives

| Objective | Current achievement |
| --- | --- |
| Automatic detection | A U-Net proposes membrane centrelines, with variable performance across images. |
| Pixel-level segmentation | A measurement-derived mask is generated; its anatomical accuracy remains unvalidated. |
| Thickness quantification | Inter-boundary separation is estimated in nanometres; equivalence to anatomical thickness is not established. |
| Continuity and interruptions | Unreadable and structurally unusual stretches are flagged, but true interruptions cannot be reliably distinguished from measurement failures. |
| Structural irregularities | Local deviations from the median separation of the selected membrane are visualised. |
| New morphological patterns | Exploratory analyses were performed; no new biological pattern was conclusively established. |

## Install and run

From the root of the hackathon repository, enter the project directory:

```bash
cd 1.11-membrane
conda env create -f environment.yml
conda activate lamina
```

The detector was trained on an Apple M1 Pro using MPS. Inference can run on a laptop without an NVIDIA GPU.

Follow the data setup below to use the example images, then launch the application from the project directory:

```bash
python -m streamlit run app/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Getting the data

The original microscopy images are **not included** in this repository. They are available through the [NOMAD dataset](https://nomad.physik.hu-berlin.de/projects/NE1mfyAZTMGXYMzBg_bhCQ/files).

Download the dataset and point the application at the directory containing the NOMAD folder.

**macOS/Linux:**

```bash
export LAMINA_DATA=/path/to/data
```

**Windows PowerShell:**

```powershell
$env:LAMINA_DATA = "C:\path\to\data"
```

The directory should have the following structure:

```text
data/
└── NOMAD/
    ├── TEM_nxs_files/
    │   ├── Os80_IIb_11.nxs
    │   ├── Os80_IIb_11_Basallamina.nxs
    │   └── ...
    └── SEM_nxs_files/
```

If `LAMINA_DATA` is not set, the application looks for the dataset in `./data/`. Without the example dataset, the application can still be used with your own image via **My file**.

The optional mouse kidney example is from the Wellcome collection (B0008764, CC BY 4.0). It requires the corresponding image in the data directory; the prepared example uses AI-assisted traces, not expert annotations.

### Image calibration

The native pixel size differs across the supplied TEM images. Calibration is obtained from the individual NeXus image axes rather than assuming a common pixel size from the dataset documentation.

| Native pixel size (nm/px) | TEM image IDs |
| ---: | --- |
| 3.38 | 17, 26, 44, 46 |
| 5.51 | 11, 28, 38, 39 |
| 15.61 | 05 |

The coarsest image (TEM 05) was excluded from detector development and evaluation because the boundaries could not be resolved reliably. The SBF-SEM image was also unsuitable for the two-boundary measurement procedure.

Detection operates on a common working grid, whereas the measurement uses each image's native calibration. Separation results from different native pixel-size groups are reported separately because they are sensitive to spatial resolution.

## Using the application

The application follows four steps in the sidebar:

1. **Tissue:** select Lung for the two-boundary method, or Kidney or other for the experimental single-dark-band method.
2. **Image:** select an example or upload a NeXus, TIF, PNG or JPG image.
3. **Scale:** use the NeXus metadata, enter a known pixel size, or select the two ends of the scale bar and enter its labelled length.
4. **Membrane line:** use the automatic proposal, the expert marking (if available), or draw your own centreline.

Inspect the automatic proposal before interpreting the measurements. If the automatic line does not follow the desired membrane, press **Edit this line** to move, add or delete its points, or choose **Draw it myself** to trace it from scratch. After editing, press **Measure** to update the results.

### Results tabs

- **Summary:** median separation, interquartile range, readable fraction, approximate evaluated length and an annotated image showing regions of interest.
- **Measurements:** individual measurements, intensity profiles at selected locations, summary statistics and CSV export (lung mode).
- **Mask:** the reconstructed region between the detected dark boundaries and, if available, the expert's painted annotation. Smoothing and gap filling are optional display-only operations; Dice and PNG export refer to the original measured mask.
- **Report:** a one-page summary that can be exported as PDF or PNG.
- **Compare:** overlay the available localisation methods in lung mode, or compare your own tracing with the expert's tracing when an annotation is available.
- **Method & tests:** an explanation of the measurement procedure, validation and limitations.

### Interpreting the colour-coded map

| Colour | Meaning |
| --- | --- |
| White | No local deviation flagged |
| Red | Locally increased separation |
| Blue | Locally decreased separation |
| Violet | Possible structural interruption (lung mode only) |
| Black | Measurement unavailable |

In lung mode, the wider and narrower flags refer to sustained local deviations relative to the median of the selected membrane, not to a population reference interval. The flagging procedure uses a local median over 300 nm and thresholds of ±25%, with stretches of at least 500 nm listed for inspection.

A possible interruption indicates an unusual local intensity profile, not a confirmed anatomical break. An unflagged stretch is not necessarily normal or continuous.

## Measurement and evaluation methods

### 1. Inter-boundary separation

For the lung method, intensity profiles are sampled along the local normal to the centreline at positions spaced 25 nm apart. The native image calibration is used and the transverse profiles are represented on a 1 nm interpolation grid. Interpolation enables sub-pixel localisation but does not increase the physical resolution of the original image.

For each profile:

1. Smooth a copy of the profile to locate candidate dark minima.
2. On each side of the centreline, search from 10 to 150 nm for the nearest local minimum meeting the noise-based depth criterion (3 times the estimated noise).
3. Estimate the position of each boundary by fitting a Gaussian dip to the intensity samples around the candidate minimum, with the baseline fixed at the maximum intensity between the two lines.

The Gaussian dip model is:

```math
I(x) = B - D \exp\left[-\frac{(x-\mu)^2}{2w^2}\right]
```

The separation is calculated as:

```math
s_i = \mu_{R,i} - \mu_{L,i}
```

A measurement is rejected if the required boundaries cannot be identified, the fits fail, or the depth criterion is not met. Rejected positions are retained as unavailable rather than being silently removed from the quality assessment.

![Distribution of measured separation by native pixel size](figures/04_thickness.png)

**Figure 2.** Exploratory distributions of accepted separations for the two finer pixel-size groups. The group medians are approximately 117 and 135 nm. Each group contains four images; the individual profiles are not independent biological observations. These descriptive results include images later used for held-out detector evaluation and are not a separate test of the detector.

### 2. Summary statistics

For the n accepted separations, the application reports:

```math
M = \operatorname{median}(s_1,\ldots,s_n)
```

```math
A = \frac{1}{n}\sum_{i=1}^{n}s_i
```

```math
H = \frac{n}{\sum_{i=1}^{n}1/s_i}
```

- The **median** is a robust summary of the measured separation and is the primary reported value.
- The **arithmetic mean** describes the average separation and is more sensitive to large values.
- The **harmonic mean** is particularly sensitive to small values. It is relevant to simplified parallel diffusion models, in which local conductance is inversely proportional to barrier thickness. However, the measured separation is not necessarily the complete physiological diffusion distance.
- The **interquartile range (P25–P75)** and **standard deviation** describe the variation among accepted positions, not uncertainty between patients.

An erroneously small fitted separation can substantially distort the harmonic mean, and rejected measurements may introduce selection bias. These effects were observed in the exploratory analysis and should be considered when interpreting the results.

### 3. Centreline detection

The primary localisation metric is **centreline F1 at a physical tolerance of 50 nm**, rather than pixel accuracy. The expert's annotation is a painted band of approximately fixed width along a stroke; its width depends partly on the annotation brush settings.

- **Precision:** fraction of predicted centreline points within 50 nm of the expert reference centreline.
- **Recall:** fraction of expert centreline points within 50 nm of a predicted centreline point.

```math
F_1 = \frac{2PR}{P+R}
```

F1 is not the percentage of membrane found. Recall describes coverage of the expert reference, while precision describes agreement of the predicted points with that reference. The expert annotations may not cover every membrane in an image.

Pixel accuracy is not a useful primary metric in this setting because the annotated membrane occupies only a small fraction of each image.

### 4. Pixel-level mask

A binary mask is reconstructed between the two fitted boundary positions along the selected centreline. Mask overlap with the expert's painted annotation is described by the Dice coefficient:

```math
\mathrm{Dice}(A,B)=\frac{2|A\cap B|}{|A|+|B|}
```

Here, A is the measured mask and B is the expert's painted annotation. This is a measure of overlap, not an independent validation of anatomical thickness: the painted band's width reflects the annotation brush and may differ from the measured region.

## Validation and results

Validation separates **measurement performance** on controlled synthetic profiles from **localisation performance** on real TEM images.

### 1. Synthetic measurement validation

Synthetic profiles and images were generated with prescribed boundary separations to evaluate the non-trained measurement algorithm.

Under controlled conditions, the median separation bias was below 1 nm. Individual errors were larger, particularly for faint boundaries and textured images. The fitted uncertainties also showed undercoverage on textured simulated images, so they should not be interpreted as fully calibrated measurement uncertainties.

![Synthetic profile validation](figures/02_validated_1d.png)

**Figure 3.** Measurement validation with synthetic intensity profiles of known separation. This evaluates the ruler under controlled conditions, independently of automatic membrane localisation.

### 2. Detector development and evaluation

Eight annotated TEM images were retained for detector development and evaluation:

| Dataset | TEM image IDs | Number of images |
| --- | --- | ---: |
| Development / cross-validation | 11, 17, 26, 28, 38 | 5 |
| Held-out detector evaluation | 39, 44, 46 | 3 |

The development set was used for leave-one-image-out cross-validation. The three held-out images were excluded from model training and were evaluated with frozen detector configurations. They were included in earlier exploratory measurement analyses and prior detector evaluations, so the final results should not be interpreted as an independent external prospective validation.

The deployed U-Net variant achieved a mean centreline F1 of **0.721** at 50 nm during leave-one-image-out cross-validation. A second, non-deployed experimental variant achieved 0.738.

### 3. Final held-out evaluation

The table below reports the results from the final frozen application configuration.

| Metric | TEM 39 | TEM 44 | TEM 46 |
| --- | ---: | ---: | ---: |
| Native pixel size (nm/px) | 5.51 | 3.38 | 3.38 |
| Centreline F1 @ 50 nm | 0.640 | 0.933 | 0.579 |
| Precision (%) | 74.1 | 98.5 | 74.3 |
| Recall (%) | 56.3 | 88.7 | 47.4 |
| Expert median on matched stretches (nm) | 136.8 | 119.3 | 120.1 |
| Automatic median on matched stretches (nm) | 141.2 | 121.7 | 115.6 |
| Matched-stretch difference (nm) | +4.4 | +2.4 | −4.5 |
| Expert median along whole reference line (nm) | 142.5 | 122.9 | 126.8 |
| Automatic median along whole predicted line (nm) | 140.7 | 122.8 | 117.4 |
| Whole-line difference (nm) | −1.8 | −0.03 | −9.4 |
| Matched length (µm) | 11.95 | 16.78 | 5.35 |
| Random-line trials with larger absolute disagreement (%) | 100 | 100 | 70 |

Source: [final evaluation CSV](results/test_final/test_final.csv) and [JSON](results/test_final/test_final.json). Differences are calculated as automatic minus expert using unrounded values.

**Interpretation.** On matched stretches, measurements derived from automatic and expert centrelines agreed within 5 nm. This assesses agreement between two ways of placing the centreline, not absolute measurement accuracy against an independent physical thickness reference.

Whole-line results also depend on which stretches were detected or selected. The detector performed particularly well on TEM 44, whereas recall on TEM 46 was below 50%. The random-line control (20 trials per image) was less convincing on TEM 46, where 30% of trials performed at least as well as the automatic line according to the median-agreement metric.

### 4. Comparison with alternative approaches

| Method | Development-set result |
| --- | --- |
| Deployed U-Net | Mean centreline F1 @ 50 nm = 0.721 |
| Ridge filter with fitted geometric parameters | Mean centreline F1 @ 50 nm = 0.215 |
| Hybrid (U-Net + ridge filter) | No improvement on the five development images |

![Ridge-filter localisation and comparison with U-Net reference scores](figures/figure22_method_vs_model.png)

**Figure 4.** Ridge-filter performance on held-out development images, with reference scores for an earlier U-Net baseline (0.530) and the best experimental variant (0.738). The current application uses the variant with mean F1 of 0.721.

Early rule-based detectors produced large numbers of false detections because the two-boundary intensity pattern is not specific to the basement membrane. This motivated the use of a neural network for localisation and a separate deterministic procedure for measurement.

The unsuccessful approaches and exploratory results are documented in the [scientific report](docs/COMPLETE_REPORT.md). Not all intermediate output files are distributed in this repository.

### 5. Continuity and experimental kidney analysis

The interruption flag detected approximately 38–68% of simulated 500 nm erased stretches and also flagged 8–12% of intact stretches. This demonstrates partial sensitivity under the tested conditions, rather than reliable identification of true anatomical gaps.

In addition, the single-dark-band method was tested on synthetic images and illustrated on one mouse kidney TEM image. This is an experimental proof of concept, based on AI-assisted tracing without an expert reference. It measures dark-band width rather than the lung inter-boundary separation; these quantities should not be compared directly.

### Reproduce the core measurement check

From the project directory, with the dataset available:

**macOS/Linux:**

```bash
PYTHONPATH=app:src python app/verify_core.py
```

**Windows PowerShell:**

```powershell
$env:PYTHONPATH = "app;src"
python app/verify_core.py
```

See the [scientific report](docs/COMPLETE_REPORT.md) for further experimental descriptions and validation details.

## Literature grounding with Valency

Four questions that our own data could not answer were put to Valency (semantic search over about 41.5 million PubMed records plus arXiv, bioRxiv and medRxiv). Asked the same question in the same words, Valency returned the one paper with the key number (Weynand 1999) that PubMed keyword search and a second semantic tool did not. Five queries and about ten minutes changed five statements in our report, corrected one overstatement of our own, raised the claims backed by a linked source from 4 to 16, and showed that all nine published pipelines we found target the kidney, none the lung. Method, queries, baseline comparison and limits: [docs/literature_valency.md](docs/literature_valency.md).

## Limitations

- **Physical interpretation:** the measured inter-boundary separation has not been established as true basement membrane thickness. The anatomical identity of the two dark boundaries remains uncertain.
- **Section orientation:** the algorithm accounts for the local in-plane centreline orientation but does not correct for oblique sectioning out of the image plane.
- **Spatial resolution:** separations depend on native pixel size. Comparisons across pixel sizes require caution; the coarsest image could not be measured reliably.
- **Limited data:** only five images from one dataset were available for detector development. Generalisation to other microscopes, stains, laboratories and diseases remains untested.
- **Reference annotations:** a single expert's painted annotations are not an independent physical reference for thickness, and there is no second observer to assess inter-observer variability.
- **Measurement selection:** rejected locations may differ systematically from accepted ones. The reported distribution describes accepted positions along the selected lines.
- **Spatial dependence:** neighbouring profiles are correlated. The large number of sampled positions does not imply a large number of independent biological samples.
- **Continuity and irregularity:** the flags are prompts for visual inspection. Unreadable positions are not necessarily true breaks, and readable positions are not proof of membrane presence. Relative width flags are not diagnostic thresholds.
- **Kidney and other tissues:** the experimental one-band method is not validated for clinical use or for generalisation to other organs.
- **Clinical use:** LaminaCaliper has not been validated against clinical outcomes and is not intended for diagnosis.

## Repository structure

```text
1.11-membrane/
├── app/             # Streamlit interface and measurement workflow
├── src/             # Core analysis and supporting modules
├── experiments/     # Experimental analysis scripts
├── archive/         # Earlier and unsuccessful approaches
├── models/          # Detector checkpoints
├── figures/         # Selected project figures
├── results/         # Stored numerical results and supporting runtime files
├── docs/            # Report and literature notes
├── tests/           # Verification-related files
├── environment.yml
└── README.md
```

Further documentation:

- [Scientific report and experimental history](docs/COMPLETE_REPORT.md)
- [Literature notes](docs/literature_valency.md)
- [Selected figures](figures/)
- [Stored results](results/)

## Licence

See [LICENSE](LICENSE) for the project licence. The original NOMAD dataset is not distributed with this repository and is subject to its own terms.

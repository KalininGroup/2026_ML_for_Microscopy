# Can we trust the atoms?

**When an image gets cleaner, do its atomic measurements get better?** Build a system that locates atomic columns, detects changes in measured positions or column detections after enhancement, and identifies unreliable measurements.

A public-data challenge for [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/), open to every site. Run the starter on a laptop or in Google Colab; no GPU is needed.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DL4EM/michack3-trustworthy-atoms/blob/main/notebooks/01_getting_started.ipynb) **or [run locally](#run-locally)**

## The scientific problem

Atomic-resolution scanning transmission electron microscopy (STEM) helps researchers study the arrangement of materials at interfaces, around defects and within nanoparticles. Measuring the positions and spacings of projected atomic columns can reveal changes in lattice structure and, with suitable calibration and analysis, local strain. In this challenge, the objects we locate are **atomic columns in a two-dimensional projection**: a detected peak can represent several atoms along the beam direction.

These measurements become difficult when images are noisy or some columns have weak contrast. Denoising can make a lattice easier to see, but it can also shift a peak, merge neighboring peaks, suppress a weak column or introduce a peak that the original data do not support. A small change in the image can therefore change a measured spacing or the apparent location of a structural irregularity. A missing detection may look like a defect; it does not by itself establish that an atom is physically absent. Visual sharpness alone gives little guidance about which measurements survived enhancement faithfully.

The central question is **whether enhancement improves the measurements, and whether we can tell when it fails**. Compare the same column finder before and after denoising so that the effect of enhancement can be isolated. Look at both detection and position accuracy: a method may locate its surviving detections more precisely while missing difficult columns. The starter already illustrates this tradeoff on the experimental images, where Gaussian smoothing reduces the error among matched columns but also lowers detection F1. Confidence should help distinguish dependable measurements from images or regions that need closer inspection.

The public datasets let you approach this question from two directions. Procedural synthetic scenes provide known column coordinates and repeated noise variants, making it possible to examine how errors change with noise while keeping the underlying scene fixed. Experimental STEM images then test whether the method transfers to real contrast and structure. The synthetic scenes use Gaussian peaks, so success there may not carry over to experiment. Experimental annotations are approximate references, which makes inspecting overlays and explaining disagreements part of the scientific work.

Teams can investigate which coordinates remain stable after enhancement, where columns are gained or lost in the detection results, and whether confidence learned on synthetic data predicts failures on real images. You might improve a detector, compare denoisers, calibrate a reliability estimate or flag regions for review. A strong method that works directly on raw images is equally useful. The aim is to understand when an image supports a reliable structural measurement and to make the remaining uncertainty visible.

## Start here

### Google Colab

Click the badge, then choose **Runtime → Run all**. The notebook installs the starter and runs a small CPU example automatically. No local installation is needed. Save a copy in Drive to keep your changes. A separate cell runs the **1.33 MB public experimental dataset** when you enable it.

For your own GPU model, select **Runtime → Change runtime type → GPU** before running setup. The NumPy/SciPy baseline uses the CPU; GPU availability varies. The notebook includes results export. See the [Colab guide](docs/COLAB.md) for hardware and saving work.

### Run locally

Python 3.10 or newer; no GPU required:

```bash
git clone https://github.com/DL4EM/michack3-trustworthy-atoms.git
cd michack3-trustworthy-atoms
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
jupyter lab notebooks/01_getting_started.ipynb
```

Run the notebook cells from the top. On Windows PowerShell, use `py -m venv .venv` and `.venv\Scripts\Activate.ps1` for the environment steps.

## Public data

Start with ten annotated ParticleLocSeg STEM images (**1.33 MB**) using the notebook's public-data cell or the [download commands](data/README.md#run-the-experimental-dataset). Develop on synthetic validation scenes, freeze your method, then evaluate experimental transfer.

The [controlled noise ladder](data/README.md#use-the-controlled-noise-ladder) adds 500 synthetic scenes with 12 noise variants each (**1.05 GB**). Keep variants of each scene in one split. The larger training set and Wei transfer dataset are optional.

**Wei data correction:** the optional importer now excludes ten mismatched `/raw` records (`0145`–`0154`), leaving 94 images in the audited download. If you already prepared Wei data, pull this update and prepare it again in a new directory before scoring. See the [integrity notice and grouping guidance](data/README.md#wei-integrity-notice).

## What to submit

1. A runnable method and environment instructions, with declared external training data/models.
2. Coordinates and image confidence using the [prediction CSV contract](docs/evaluation.md#prediction-format).
3. Full-coverage detection and localization results, plus reliability versus coverage. Include every evaluation image, even failures.
4. One figure showing original/enhanced images, references, predictions, and unreliable regions; discuss at least one failure.
5. A short scientific interpretation: what does the data demonstrate, and what does it not establish?

Evaluate your predictions using the supplied scorer:

```bash
python -m atoms_challenge.cli evaluate --data data/prepared/experimental --predictions outputs/experimental/predictions.csv --method gaussian --out outputs/rescored
```

Use the shared **2-pixel** matching tolerance and **F1 ≥ 0.8** image-success threshold. See [evaluation rules](docs/evaluation.md), [data and licenses](data/README.md), and [baseline results](docs/baseline-results.md).

## A manageable three-day project

- **Day 1:** reproduce raw versus Gaussian baseline; inspect coordinate conventions, grouped splits, and failures.
- **Day 2:** improve either localization, enhancement reliability, or confidence. Keep the comparison controlled.
- **Day 3:** freeze the method, evaluate transfer, explain the tradeoff, and prepare a short demonstration.

The baseline normalizes intensities, optionally applies a Gaussian filter, finds local maxima and refines positions with a local centroid. Improve any component while keeping the comparison controlled.

## License and attribution

Original starter code and documentation: [MIT](LICENSE). ParticleLocSeg and the Wei benchmark retain **CC BY 4.0** licenses; cite the datasets and associated papers listed in [data/README.md](data/README.md). Downloaded datasets and generated outputs are excluded from Git.

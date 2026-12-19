# Trust the field

**When is an electron hologram good enough?** Explore how to tell whether a reconstructed phase measurement can be trusted.

A challenge for [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/), open to every site. Start with a small CPU example, then explore public experimental holograms. The starter measures phase and phase gradients; interpreting electric or magnetic fields requires further separation and calibration.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DL4EM/michack3-trustworthy-holography/blob/main/notebooks/01_getting_started.ipynb) **or [run locally](#run-locally)**

## The scientific problem

An off-axis electron hologram records interference between an electron wave that has passed through or near a specimen and a reference wave. The resulting fringes encode their relative phase. Reconstructing that phase reveals information about electric potentials and magnetic fields encountered by the electrons. A separate reference hologram helps correct instrumental phase contributions. With electrostatic and magnetic contributions separated, and the appropriate spatial calibration and specimen geometry, phase gradients can support quantitative field mapping.

The difficult part is knowing whether a small phase signal is real. Weak fringes and counting noise can make phase retrieval unstable. Drift can misalign observations, while an imperfect reference can introduce a persistent phase offset or gradient. Fourier filtering and denoising may still produce a smooth, plausible map. Visual smoothness therefore says little about whether a weak feature, or a measurement taken from it, is accurate. A method needs to identify failures as well as recover a signal.

Acquiring more frames can reduce independent random noise when the specimen, imaging conditions and reference remain stable. It cannot repair a biased reference, an incorrectly selected Fourier sideband or a specimen that changes during acquisition. Averaging across drift or changing structures may even blur the information of interest. This makes acquisition a scientific decision: another frame is useful only if it is likely to improve the measurement, rather than make an incorrect estimate look more precise.

The challenge is to connect measurement confidence to that decision. Can you distinguish a reliable phase difference from a noisy or biased one? Does the reported uncertainty describe the observed error, including difficult cases? Can the method recognise when more observations will help and when the measurement should be flagged as invalid? The starter makes these questions concrete by measuring the phase difference between two image regions and choosing whether to **accept**, **acquire more**, or report **invalid**. The same reasoning matters when a phase gradient is later interpreted as a physical field.

The two data sources answer different parts of the problem. The supplied synthetic holograms vary count level and fringe visibility, with known phase and independent noisy object/reference pairs. You can measure reconstruction error, examine interval coverage and replay acquisition decisions. The public vacuum holograms expose real fringe structure, detector conditions and reconstruction artifacts. They let you inspect whether your reconstruction behaves sensibly on experimental data, but their exposure-labelled pairs are not independent repeats for the sequential scorer. Use both: exact synthetic truth for controlled comparisons, and real images to uncover assumptions that deserve closer examination.

## Start here

Choose **File → Save a copy in Drive**, then **Runtime → Run all**. Setup installs the code and preserves your edits on reruns. The default example runs on CPU; no local installation or laptop GPU is needed.

For the optional PyTorch example, choose **Runtime → Change runtime type → GPU**; availability varies. NumPy/SciPy stay on CPU. Save your notebook and download the results ZIP before disconnecting. See [the Colab guide](docs/colab.md).

### Run locally

With Git and Python 3.10 or newer:

```bash
git clone https://github.com/DL4EM/michack3-trustworthy-holography.git
cd michack3-trustworthy-holography
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,notebook]'
jupyter lab notebooks/01_getting_started.ipynb
```

In Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`.

For a terminal run, use `python -m holo_challenge.demo --output results/demo`. Run checks with `python -m pytest`.

## What to build

Produce a phase map, the quantitative phase measurement, an uncertainty interval and an acquisition decision. You could improve uncertainty estimation, detect reconstruction failures, or compare a denoiser against raw reconstruction at the same spatial resolution. Non-neural methods are welcome.

The baseline reconstructs six 128 × 128 procedural scenes and measures the phase difference between two rectangles. At 4, 8 and 16 independent object/reference pairs, it checks sideband visibility and interval width. Both object and reference frames count toward acquisition cost.

The output includes measurements, summaries, replay history and a plot. Develop with `--split validation`; freeze your method before using `--split test`.

## Public experimental data

The [HoloDenoiser release](https://zenodo.org/records/22226804) provides an **82 MB**, **CC BY 4.0** vacuum-hologram archive:

```bash
python -m holo_challenge.download
```

The downloader verifies size, checksum, archive safety and TIFF decoding, and records file hashes and object/reference pairing.

Set `RUN_PUBLIC = True` in the notebook to reconstruct a verified pair and inspect its Fourier sideband. These exposure-labelled images support reconstruction diagnostics; they are not repeated independent frames for sequential uncertainty scoring. See [data notes](data/README.md) for attribution and the open ER-C YIG and magnetite extensions.

## Evaluation

Report phase/gradient error, interval coverage and width, accepted-case coverage, wrong accepts and frame cost together. Compare with the fixed 4-pair and 16-pair controls.

See [the evaluation protocol](docs/evaluation.md) for metric definitions and uncertainty assumptions, and [baseline results](docs/baseline-results.md) for a reproducible comparison.

## Three-day scope

- **Day 1:** reproduce the reconstruction and controls; inspect synthetic phase and the public vacuum pair.
- **Day 2:** improve one reliability component and test failure cases, keeping related scenes/acquisitions together.
- **Day 3:** freeze choices, evaluate held-out scenes and demonstrate your measurement and decision display.

Submit runnable code, declared training data and models, a comparison with the controls, and success/failure examples.

## Rights

Starter code: [MIT](LICENSE). Datasets retain their **CC BY 4.0** licences and attribution requirements. [LiberTEM-holo](https://github.com/LiberTEM/LiberTEM-holo) is an optional **GPLv3** reconstruction resource; its code is not bundled here. See [sources](data/README.md) and [CITATION.cff](CITATION.cff).
